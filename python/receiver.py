"""
ESP32 WebRTC Audio Receiver — Python side (CONTROLLED / answerer)

Signaling HTTP server on port 8080:
  POST /push  — ESP32 sends its SDP offer / ICE candidates here
  GET  /pull  — ESP32 polls for our SDP answer / ICE candidates
  GET  /status — connection status

Usage:
  python receiver.py [--host 0.0.0.0] [--port 8080] [--output recording.wav] [--mic]
"""

import argparse
import asyncio
import json
import logging
import time
import wave
from collections import deque

import numpy as np
import av
import sounddevice as sd
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, RTCIceCandidate
from aiortc import MediaStreamTrack

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger("receiver")

# Enable debug for aiortc DTLS/ICE internals
logging.getLogger("aiortc").setLevel(logging.DEBUG)
logging.getLogger("aioice").setLevel(logging.DEBUG)

# ─── Monkey-patch aiortc DTLS for ESP32/mbedTLS compatibility ───
import aiortc.rtcdtlstransport as _dtls

_orig_create_ssl_ctx = _dtls.RTCCertificate._create_ssl_context

def _patched_create_ssl_ctx(self, srtp_profiles):
    ctx = _orig_create_ssl_ctx(self, srtp_profiles)
    ctx.set_cipher_list(
        b"ECDHE-ECDSA-AES128-GCM-SHA256:ECDHE-RSA-AES128-GCM-SHA256:"
        b"ECDHE-ECDSA-AES128-SHA:ECDHE-RSA-AES128-SHA:"
        b"ECDHE-ECDSA-AES256-SHA:ECDHE-RSA-AES256-SHA"
    )
    ctx.set_tlsext_use_srtp(b"SRTP_AES128_CM_SHA1_80")
    return ctx

_dtls.RTCCertificate._create_ssl_context = _patched_create_ssl_ctx
logger.info("Patched aiortc DTLS: added RSA ciphers + SRTP_AES128_CM_SHA1_80 only")

# ─────────────────── Microphone capture track ─────────────────────

class MicrophoneTrack(MediaStreamTrack):
    """Captures audio from the system microphone and produces av.AudioFrame."""

    kind = "audio"

    def __init__(self, sample_rate=48000, channels=1, frame_duration=0.02):
        super().__init__()
        self.sample_rate = sample_rate
        self.channels = channels
        self.frame_size = int(sample_rate * frame_duration)  # 960 @ 48kHz
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=100)
        self._loop = asyncio.get_event_loop()
        self._pts = 0

        self._stream = sd.InputStream(
            samplerate=sample_rate,
            channels=channels,
            dtype="int16",
            blocksize=self.frame_size,
            callback=self._audio_callback,
        )
        self._stream.start()
        logger.info(
            f"Microphone track started: {sample_rate} Hz, {channels} ch, "
            f"{frame_duration*1000:.0f} ms frames ({self.frame_size} samples)"
        )

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            logger.warning(f"Mic stream status: {status}")
        data = indata.copy()
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, data)
        except asyncio.QueueFull:
            pass

    async def recv(self):
        data = await self._queue.get()

        arr = data.T.astype(np.int16)
        frame = av.AudioFrame.from_ndarray(
            arr,
            format="s16",
            layout="mono" if self.channels == 1 else "stereo",
        )
        frame.sample_rate = self.sample_rate
        frame.pts = self._pts
        self._pts += self.frame_size

        # Store decimated reference for AEC (48kHz → 8kHz)
        # Use averaging decimation (box filter) as anti-alias instead of
        # just picking every 6th sample, which creates aliasing noise
        mono = arr[0] if arr.ndim > 1 else arr
        ref_8k = mono.reshape(-1, 6).mean(axis=1).astype(np.int16)  # 960 → 160
        ref_deque.append(ref_8k)

        # Log first frame and periodically
        frame_num = self._pts // self.frame_size
        if frame_num == 1:
            peak = int(np.max(np.abs(arr)))
            logger.info(
                f"Mic first frame: shape={arr.shape}, peak={peak}, "
                f"rate={self.sample_rate}, pts={frame.pts}"
            )
        if frame_num % 250 == 0:
            peak = int(np.max(np.abs(arr)))
            logger.info(f"Mic TX: sent {frame_num} frames, peak={peak}")

        return frame

    def stop(self):
        super().stop()
        if self._stream.active:
            self._stream.stop()
            self._stream.close()
            logger.info("Microphone track stopped")


# ─────────────────────── Global state ───────────────────────────

pc: RTCPeerConnection | None = None
mic_track: MicrophoneTrack | None = None
outgoing_queue: asyncio.Queue = None
connected = False
audio_frames: list = []            # AEC-cleaned frames for WAV
ref_deque: deque = deque(maxlen=500)  # ring buffer of ref frames for real-time AEC
echo_canceller = None              # RealtimeAEC instance (created when mic enabled)
output_file: str | None = None
enable_mic: bool = False
aec_delay_frames: int = 8          # --aec-delay: reference pre-delay frames

# ─────────────────────── Audio consumer ─────────────────────────

actual_sample_rate = 8000

async def consume_audio(track):
    """Receive audio frames from ESP32 and apply real-time AEC."""
    global audio_frames, actual_sample_rate
    logger.info("Started consuming audio from ESP32")
    frame_count = 0
    while True:
        try:
            frame = await track.recv()
        except Exception as e:
            logger.info(f"Audio track ended: {e}")
            break

        if frame_count == 0:
            actual_sample_rate = frame.sample_rate
            logger.info(
                f"First audio frame: format={frame.format.name}, "
                f"rate={frame.sample_rate}, samples={frame.samples}, "
                f"channels={len(frame.layout.channels)}, "
                f"planes={len(frame.planes)}"
            )

        # Convert to int16
        arr = frame.to_ndarray()
        if arr.dtype in (np.float32, np.float64):
            arr = (arr * 32767).clip(-32768, 32767).astype(np.int16)

        # Flatten to 1-D mono
        if arr.ndim > 1:
            mic_mono = arr[0]
        else:
            mic_mono = arr

        # ── Real-time NLMS AEC ──
        if echo_canceller is not None and len(ref_deque) > 0:
            chunk = 160  # frame size for AEC
            cleaned_chunks = []
            for offset in range(0, len(mic_mono), chunk):
                mic_chunk = mic_mono[offset:offset + chunk]
                if len(mic_chunk) < chunk:
                    pad = np.zeros(chunk, dtype=np.int16)
                    pad[:len(mic_chunk)] = mic_chunk
                    mic_chunk = pad

                if len(ref_deque) > 0:
                    ref_chunk = ref_deque.popleft()
                else:
                    ref_chunk = np.zeros(chunk, dtype=np.int16)

                if len(ref_chunk) < chunk:
                    pad = np.zeros(chunk, dtype=np.int16)
                    pad[:len(ref_chunk)] = ref_chunk
                    ref_chunk = pad

                cleaned = echo_canceller.process_frame(mic_chunk, ref_chunk)
                cleaned_chunks.append(cleaned)

            orig_len = len(arr[0]) if arr.ndim > 1 else len(arr)
            mic_mono = np.concatenate(cleaned_chunks)[:orig_len]

        audio_frames.append(mic_mono)
        frame_count += 1
        if frame_count % 250 == 0:
            aec_status = "OFF"
            if echo_canceller is not None:
                aec_status = f"ON, ref_deque={len(ref_deque)}"
            logger.info(
                f"RX {frame_count} frames, AEC={aec_status}, "
                f"mic_peak={int(np.max(np.abs(mic_mono)))}"
            )

# ─────────────────── Signaling HTTP handlers ────────────────────

async def handle_push(request: web.Request) -> web.Response:
    """ESP32 pushes its SDP offer or ICE candidates here."""
    global pc, connected, mic_track, audio_frames, echo_canceller

    body = await request.text()
    try:
        msg = json.loads(body)
    except json.JSONDecodeError:
        return web.Response(status=400, text="Invalid JSON")

    msg_type = msg.get("type", "")
    logger.info(f"POST /push: type={msg_type}, {len(body)} bytes")

    if msg_type == "offer":
        sdp = msg.get("sdp", "")
        if not sdp:
            return web.Response(status=400, text="Missing sdp field")

        logger.info("=== ESP32 SDP OFFER ===")
        for line in sdp.split("\r\n"):
            logger.info(f"  {line}")
        logger.info("=== END OFFER ===")

        # Close previous connection
        if mic_track is not None:
            mic_track.stop()
            mic_track = None
        if pc is not None:
            await pc.close()

        # Reset state
        audio_frames = []
        ref_deque.clear()
        if echo_canceller is not None:
            echo_canceller.reset()   # reuse the already-created instance

        pc = RTCPeerConnection()

        @pc.on("connectionstatechange")
        async def on_conn_state():
            global connected
            logger.info(f"Connection state: {pc.connectionState}")
            if pc.connectionState == "connected":
                connected = True
            elif pc.connectionState in ("failed", "closed", "disconnected"):
                connected = False

        @pc.on("track")
        def on_track(track):
            logger.info(f"Received {track.kind} track from ESP32")
            if track.kind == "audio":
                asyncio.ensure_future(consume_audio(track))

        # Set remote offer
        offer = RTCSessionDescription(sdp=sdp, type="offer")
        await pc.setRemoteDescription(offer)

        # Add mic track if enabled
        if enable_mic:
            mic_track = MicrophoneTrack(sample_rate=48000, channels=1)
            for t in pc.getTransceivers():
                if t.kind == "audio":
                    t.direction = "sendrecv"
                    t.sender.replaceTrack(mic_track)
                    logger.info(
                        f"Audio transceiver set to sendrecv "
                        f"(was {t.currentDirection})"
                    )
                    break
            else:
                logger.warning("No audio transceiver found — mic not attached!")

            # Create (or reuse) block-NLMS echo canceller
            if echo_canceller is None:
                from aec import RealtimeAEC
                echo_canceller = RealtimeAEC(ref_delay_frames=aec_delay_frames)
                logger.info(f"AEC created with ref_delay_frames={aec_delay_frames}")

        # Create answer
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        # Wait for ICE gathering
        deadline = time.time() + 5.0
        while pc.iceGatheringState != "complete" and time.time() < deadline:
            await asyncio.sleep(0.1)

        answer_sdp = pc.localDescription.sdp
        logger.info("=== PYTHON SDP ANSWER ===")
        for line in answer_sdp.split("\r\n"):
            logger.info(f"  {line}")
        logger.info("=== END ANSWER ===")

        answer_msg = {"type": "answer", "sdp": answer_sdp}
        await outgoing_queue.put(json.dumps(answer_msg))
        logger.info(f"Queued SDP answer ({len(answer_sdp)} bytes)")

        return web.Response(text="OK")

    elif msg_type == "candidate":
        candidate_str = msg.get("candidate", "")
        if candidate_str and pc:
            try:
                sdp_mid = msg.get("sdpMid", "0")
                sdp_mline_index = msg.get("sdpMLineIndex", 0)
                candidate = RTCIceCandidate(
                    sdpMid=sdp_mid,
                    sdpMLineIndex=sdp_mline_index,
                    candidate=candidate_str,
                )
                await pc.addIceCandidate(candidate)
                logger.info("Added ICE candidate from ESP32")
            except Exception as e:
                logger.warning(f"Failed to add ICE candidate: {e}")
        return web.Response(text="OK")

    return web.Response(status=400, text=f"Unknown type: {msg_type}")


async def handle_pull(request: web.Request) -> web.Response:
    try:
        msg = outgoing_queue.get_nowait()
        logger.info(f"GET /pull: returning {len(msg)} bytes")
        return web.Response(text=msg, content_type="application/json")
    except asyncio.QueueEmpty:
        return web.Response(status=204)


async def handle_status(request: web.Request) -> web.Response:
    state = pc.connectionState if pc else "no_peer"
    return web.Response(
        text=json.dumps({"connected": connected, "state": state}),
        content_type="application/json",
    )


# ────────────────────── Shutdown / WAV save ─────────────────────

def save_wav(filename, frames):
    """Save AEC-cleaned audio frames to WAV with volume normalization."""
    if not frames:
        logger.info("No audio frames to save")
        return

    all_samples = np.concatenate(frames)
    if all_samples.ndim > 1:
        all_samples = all_samples[0]

    all_samples = all_samples.astype(np.float64)

    # Normalize volume — scale to ~90% of int16 range
    peak = np.max(np.abs(all_samples))
    if peak > 0:
        gain = 29000.0 / peak
        all_samples = (all_samples * gain).clip(-32768, 32767)
        logger.info(f"Normalized audio: gain={gain:.1f}x (peak was {peak:.0f})")

    all_samples = all_samples.astype(np.int16)

    sr = actual_sample_rate
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(all_samples.tobytes())

    duration = len(all_samples) / sr
    logger.info(f"Saved {duration:.1f}s of audio to {filename} @ {sr} Hz")


async def on_shutdown(app):
    global pc, mic_track
    if mic_track:
        mic_track.stop()
        mic_track = None
    if pc:
        await pc.close()
        pc = None
    if output_file and audio_frames:
        save_wav(output_file, audio_frames)


# ──────────────────────────── Main ──────────────────────────────

def main():
    global outgoing_queue, output_file, enable_mic, aec_delay_frames

    parser = argparse.ArgumentParser(description="ESP32 WebRTC Audio Receiver")
    parser.add_argument("--host", default="0.0.0.0", help="Listen address")
    parser.add_argument("--port", type=int, default=8080, help="Listen port")
    parser.add_argument("--output", "-o", default="recording.wav",
                        help="Output WAV file for recorded audio")
    parser.add_argument("--mic", action="store_true",
                        help="Capture microphone and send to ESP32 speaker")
    parser.add_argument(
        "--aec-delay", type=int, default=8, metavar="FRAMES",
        help=(
            "AEC reference pre-delay in frames (1 frame = 20 ms at 8 kHz). "
            "Increase if echo is still audible after convergence. "
            "Typical range: 5–20  (default: 8 = 160 ms)"
        ),
    )
    args = parser.parse_args()

    output_file = args.output
    enable_mic = args.mic
    aec_delay_frames = args.aec_delay
    outgoing_queue = asyncio.Queue()

    app = web.Application()
    app.on_shutdown.append(on_shutdown)
    app.router.add_post("/push", handle_push)
    app.router.add_get("/pull", handle_pull)
    app.router.add_get("/status", handle_status)

    logger.info(f"Signaling server starting on http://{args.host}:{args.port}")
    logger.info(f"Recording audio to: {args.output}")
    if enable_mic:
        logger.info(
            f"Microphone capture ENABLED — will send audio to ESP32; "
            f"AEC delay={aec_delay_frames} frames ({aec_delay_frames * 20} ms)"
        )
    else:
        logger.info("Microphone capture disabled (use --mic to enable)")
    logger.info("Waiting for ESP32 to connect...")
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
