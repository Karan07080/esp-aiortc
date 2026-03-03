"""
ESP32 WebRTC Audio Receiver

Usage:
  python receiver.py --mic              # receive + AEC
  python receiver.py --mic --diagnose   # diagnose ESP32 mic issues first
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

_boot_time = time.time()

class BootMsFormatter(logging.Formatter):
    def format(self, record):
        ms = int((time.time() - _boot_time) * 1000)
        return f"I ({ms:7d}) {super().format(record)}"

_handler = logging.StreamHandler()
_handler.setFormatter(BootMsFormatter("%(name)s: %(message)s"))
logging.root.handlers = []
logging.basicConfig(level=logging.DEBUG, handlers=[_handler])
logger = logging.getLogger("receiver")
logging.getLogger("aiortc").setLevel(logging.WARNING)
logging.getLogger("aioice").setLevel(logging.WARNING)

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


# ── Global state ──────────────────────────────────────────────────────────────
pc             = None
source_track   = None
outgoing_queue = None
connected      = False
audio_frames     = []
raw_audio_frames = []
ref_list: list = []
echo_canceller = None
last_ref       = None
output_file    = None
enable_mic     = False
diagnose_mode  = False
aec_delay_frames   = 31  # Auto-detected: 620ms round-trip
aec_delay_detected = False
actual_sample_rate = 8000
AEC_RATE           = 8000
_esp_frame_index   = 0
_ref_frame_index   = 0
_drift_correction  = 0
_esp_frames_at_last_sync = 0
_ref_frames_at_last_sync = 0
_sync_interval     = 500
MIC_PEAK_THRESHOLD = 50

# Delay detection buffers — accumulate first ~3 seconds for cross-correlation
_delay_detect_mic  = []
_delay_detect_ref  = []
DELAY_DETECT_FRAMES = 150  # 150 frames × 20ms = 3 seconds


# ── Helpers ───────────────────────────────────────────────────────────────────

def _downsample_simple(mic_mono: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """
    Simple integer decimation — IDENTICAL to original code.
    No scipy, no FIR filter, no artifacts.
    Only called when AEC is active and from_rate != to_rate.
    """
    if from_rate == to_rate:
        return mic_mono
    ratio = from_rate // to_rate
    if ratio < 1 or len(mic_mono) < ratio:
        return mic_mono
    trim = (len(mic_mono) // ratio) * ratio
    return mic_mono[:trim].reshape(-1, ratio).mean(axis=1).astype(np.int16)


def _ensure_len(arr: np.ndarray, n: int) -> np.ndarray:
    if len(arr) >= n:
        return arr[:n]
    out = np.zeros(n, dtype=np.int16)
    out[:len(arr)] = arr
    return out


def _get_ref(esp_idx: int) -> np.ndarray:
    global last_ref
    eff    = aec_delay_frames + _drift_correction
    target = max(0, esp_idx - eff)
    while ref_list and ref_list[0][0] < target - 10:
        ref_list.pop(0)
    if not ref_list:
        return last_ref if last_ref is not None else np.zeros(160, dtype=np.int16)
    best, best_dist = None, float("inf")
    for idx, ref in ref_list:
        d = abs(idx - target)
        if d < best_dist:
            best_dist, best = d, ref
        if idx > target + 30:
            break
    if best is not None:
        last_ref = best
    return last_ref if last_ref is not None else np.zeros(160, dtype=np.int16)


def _update_drift(esp_idx: int):
    global _drift_correction, _esp_frames_at_last_sync, _ref_frames_at_last_sync
    if esp_idx > 0 and esp_idx % _sync_interval == 0:
        esp_d = esp_idx - _esp_frames_at_last_sync
        ref_d = _ref_frame_index - _ref_frames_at_last_sync
        if esp_d > 0:
            c = int(round(ref_d - esp_d))
            if c != _drift_correction:
                logger.info(
                    f"Clock drift: esp={esp_d} ref={ref_d} "
                    f"correction={c} (was {_drift_correction})"
                )
                # Cap drift to ±10 frames — large drift means frame rate mismatch,
                # not actual clock drift. Without cap, drift=136 was causing
                # eff_delay=167 which completely broke reference alignment.
                _drift_correction = max(-10, min(10, c))
        _esp_frames_at_last_sync = esp_idx
        _ref_frames_at_last_sync = _ref_frame_index


def _estimate_delay():
    """Cross-correlate accumulated mic/ref to find the round-trip delay."""
    global aec_delay_frames, aec_delay_detected

    if not _delay_detect_mic or not _delay_detect_ref:
        return

    mic_sig = np.concatenate(_delay_detect_mic).astype(np.float64)
    ref_sig = np.concatenate(_delay_detect_ref).astype(np.float64)

    N = min(len(mic_sig), len(ref_sig))
    if N < 800:  # need at least 100ms of data
        return

    mic_sig = mic_sig[:N]
    ref_sig = ref_sig[:N]

    # Cross-correlate mic with ref — peak shows the echo delay
    corr = np.correlate(mic_sig, ref_sig, mode='full')
    # corr[N-1] = zero lag; positive lags = mic is delayed vs ref
    # We only look at positive lags (echo comes AFTER reference)
    pos_corr = corr[N - 1:]  # lags 0, 1, 2, ...

    # Look within a reasonable range (0 to 2 seconds = 0 to 16000 samples)
    max_lag_samples = min(len(pos_corr), 16000)
    peak_lag_samples = int(np.argmax(np.abs(pos_corr[:max_lag_samples])))

    # Convert samples to frames (160 samples per frame at 8kHz)
    frame_size = 160
    peak_lag_frames = peak_lag_samples // frame_size
    peak_lag_ms = peak_lag_samples / AEC_RATE * 1000

    corr_peak = float(np.abs(pos_corr[peak_lag_samples]))
    corr_zero = float(np.abs(pos_corr[0])) + 1e-12
    confidence = corr_peak / corr_zero

    # The ref signal used for detection was fetched via _get_ref() which
    # already applies aec_delay_frames as offset. So the peak lag is the
    # RESIDUAL delay beyond the current offset. Total = current + residual.
    total_delay = aec_delay_frames + peak_lag_frames
    total_ms    = total_delay * frame_size * 1000 // AEC_RATE

    logger.info(
        f"\n"
        f"  ┌─ DELAY AUTO-DETECTION ────────────────────────────────────┐\n"
        f"  │  Residual lag  : {peak_lag_samples} samples ({peak_lag_ms:.0f} ms)\n"
        f"  │  Current offset: {aec_delay_frames} frames\n"
        f"  │  Total delay   : {total_delay} frames ({total_ms} ms)\n"
        f"  │  Confidence    : {confidence:.2f}\n"
        f"  └────────────────────────────────────────────────────────────┘"
    )

    if confidence > 1.5 and peak_lag_frames > 0:
        aec_delay_frames = total_delay
        aec_delay_detected = True
        logger.info(f"Delay updated to {aec_delay_frames} frames ({total_ms} ms)")
    elif confidence > 1.5 and peak_lag_frames == 0:
        aec_delay_detected = True
        logger.info(f"Delay already correct at {aec_delay_frames} frames")
    else:
        logger.warning(
            f"Delay detection confidence too low ({confidence:.2f}), "
            f"keeping default {aec_delay_frames} frames"
        )


# ── Diagnosis ─────────────────────────────────────────────────────────────────

def _diagnose_frame(arr: np.ndarray, frame_count: int):
    if frame_count % 50 != 0:
        return
    peak      = int(np.max(np.abs(arr)))
    rms       = float(np.sqrt(np.mean(arr.astype(np.float64)**2)))
    low_bytes = arr.view(np.uint8)[0::2]
    all_low_zero = bool(np.all(low_bytes == 0))
    even_peak = int(np.max(np.abs(arr[0::2]))) if len(arr) > 1 else 0
    odd_peak  = int(np.max(np.abs(arr[1::2]))) if len(arr) > 1 else 0
    near_zero = int(np.sum(np.abs(arr) < 10))

    if peak == 0:
        verdict = "ALL ZEROS — check I2S wiring and mic power"
    elif peak < 20 and all_low_zero:
        verdict = "32-BIT I2S BUG — ESP32 fix: sample = (i2s_sample >> 8)"
    elif peak < 20:
        verdict = "EXTREMELY LOW — check mic gain, channel, I2S clock"
    elif even_peak > odd_peak * 5:
        verdict = "STEREO AS MONO — fix: mic_mono = mic_mono[0::2]"
    elif odd_peak > even_peak * 5:
        verdict = "STEREO AS MONO — fix: mic_mono = mic_mono[1::2]"
    elif near_zero > 140:
        verdict = f"MOSTLY SILENT ({near_zero}/160 near zero) — check mic placement"
    else:
        verdict = f"SIGNAL OK — peak={peak} rms={rms:.0f} — ready for AEC"

    logger.info(
        f"\n"
        f"  ┌─ ESP32 MIC DIAGNOSIS [frame {frame_count}] ───────────────────┐\n"
        f"  │  peak={peak:6d}  rms={rms:7.1f}  near_zero={near_zero}/160\n"
        f"  │  32bit_bug={str(all_low_zero):5}  even={even_peak:6d}  odd={odd_peak:6d}\n"
        f"  │  samples: {arr[:8].tolist()}\n"
        f"  │  VERDICT: {verdict}\n"
        f"  └───────────────────────────────────────────────────────────────┘"
    )


# ── Microphone track ──────────────────────────────────────────────────────────

class MicrophoneTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self, sample_rate=48000, channels=1, frame_duration=0.02):
        super().__init__()
        self.sample_rate = sample_rate
        self.channels    = channels
        self.frame_size  = int(sample_rate * frame_duration)
        self._queue      = asyncio.Queue(maxsize=200)
        self._loop       = asyncio.get_event_loop()
        self._pts        = 0
        self._fi         = 0

        self._stream = sd.InputStream(
            samplerate=sample_rate, channels=channels, dtype="int16",
            blocksize=self.frame_size, callback=self._cb)
        self._stream.start()
        logger.info(f"MicrophoneTrack @ {sample_rate} Hz")

    def _cb(self, indata, frames, time_info, status):
        try:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, indata.copy())
        except asyncio.QueueFull:
            pass

    async def recv(self):
        global _ref_frame_index
        data = await self._queue.get()
        arr  = (data.T.astype(np.float32) * 2.0).clip(-32768, 32767).astype(np.int16)

        frame = av.AudioFrame.from_ndarray(arr, format="s16", layout="mono")
        frame.sample_rate = self.sample_rate
        frame.pts         = self._pts
        self._pts        += self.frame_size

        # Store ref using same simple decimation as consume_audio uses for mic
        mono   = arr[0] if arr.ndim > 1 else arr
        ref_8k = _downsample_simple(mono, self.sample_rate, AEC_RATE)
        ref_list.append((_ref_frame_index, ref_8k))
        _ref_frame_index += 1

        if self._fi == 0:
            logger.info(f"Mic first frame: peak={int(np.max(np.abs(arr)))}")
        if self._fi % 250 == 0:
            logger.info(
                f"Mic TX: {self._fi} frames  "
                f"peak={int(np.max(np.abs(arr)))}  "
                f"ref_list={len(ref_list)}"
            )
        self._fi += 1
        return frame

    def stop(self):
        super().stop()
        if self._stream.active:
            self._stream.stop(); self._stream.close()


# ── Audio consumer ────────────────────────────────────────────────────────────

async def consume_audio(track):
    """
    This function is kept as close as possible to the original working version.
    The only additions are:
      - ref alignment by index (instead of blind deque drain)
      - clock drift correction
      - diagnosis mode
    The core frame conversion is IDENTICAL to the original.
    """
    global audio_frames, actual_sample_rate, _esp_frame_index
    logger.info("consume_audio started")
    frame_count = 0

    while True:
        try:
            frame = await track.recv()
        except Exception as e:
            logger.info(f"Track ended: {e}"); break

        if frame_count == 0:
            actual_sample_rate = frame.sample_rate
            logger.info(
                f"First audio frame: format={frame.format.name}, "
                f"rate={frame.sample_rate}, samples={frame.samples}, "
                f"channels={len(frame.layout.channels)}, "
                f"planes={len(frame.planes)}"
            )

        # ── ORIGINAL frame conversion — untouched ─────────────────────────
        arr = frame.to_ndarray()
        if arr.dtype in (np.float32, np.float64):
            arr = (arr * 32767).clip(-32768, 32767).astype(np.int16)
        if arr.ndim > 1:
            mic_mono = arr[0]
        else:
            mic_mono = arr
        # ──────────────────────────────────────────────────────────────────

        if diagnose_mode:
            _diagnose_frame(mic_mono, frame_count)

        # ── AEC (always run when enabled — no peak gating) ────────────────
        if echo_canceller is not None:
            _update_drift(_esp_frame_index)

            # Downsample to AEC rate
            ratio = actual_sample_rate // AEC_RATE
            if ratio > 1 and len(mic_mono) >= ratio:
                trim   = (len(mic_mono) // ratio) * ratio
                mic_8k = mic_mono[:trim].reshape(-1, ratio).mean(axis=1).astype(np.int16)
            else:
                mic_8k = mic_mono

            # Save raw mic BEFORE AEC for debugging
            raw_audio_frames.append(mic_8k.copy())

            # Get aligned reference
            ref_chunk = _ensure_len(_get_ref(_esp_frame_index), 160)

            # ── Delay auto-detection (first 3 seconds) ────────────────────
            if not aec_delay_detected and frame_count < DELAY_DETECT_FRAMES:
                _delay_detect_mic.append(mic_8k.astype(np.float64))
                _delay_detect_ref.append(ref_chunk.astype(np.float64))
                if frame_count == DELAY_DETECT_FRAMES - 1:
                    _estimate_delay()

            mic_peak_before = int(np.max(np.abs(mic_8k)))
            ref_peak        = int(np.max(np.abs(ref_chunk)))

            # ALWAYS run AEC — let the adaptive filter and spectral
            # subtraction handle silence/low-level signals internally.
            # Previous code gated on peak thresholds which caused
            # intermittent echo passthrough ("breaking echo").
            chunk = 160
            cleaned_chunks = []
            for offset in range(0, len(mic_8k), chunk):
                mc = mic_8k[offset:offset + chunk]
                if len(mc) < chunk:
                    pad = np.zeros(chunk, dtype=np.int16)
                    pad[:len(mc)] = mc
                    mc = pad
                cleaned_chunks.append(
                    echo_canceller.process_frame(mc, ref_chunk)
                )
            mic_mono = np.concatenate(cleaned_chunks)[:len(mic_8k)]

            mic_peak_after = int(np.max(np.abs(mic_mono)))

            if frame_count % 50 == 0:
                logger.info(
                    f"AEC[{frame_count:5d}]: "
                    f"BEFORE={mic_peak_before:6d}  "
                    f"REF={ref_peak:6d}  "
                    f"AFTER={mic_peak_after:6d}  "
                    f"ref_list={len(ref_list)}  "
                    f"eff_delay={aec_delay_frames + _drift_correction}  "
                    f"drift={_drift_correction}"
                )
        else:
            raw_audio_frames.append(mic_mono.copy())

        audio_frames.append(mic_mono)
        _esp_frame_index += 1
        frame_count += 1

        if frame_count % 250 == 0:
            logger.info(
                f"RX {frame_count} frames  "
                f"peak={int(np.max(np.abs(mic_mono)))}  "
                f"ref_list={len(ref_list)}"
            )


# ── Signaling ─────────────────────────────────────────────────────────────────

async def handle_push(request: web.Request) -> web.Response:
    global pc, connected, source_track, audio_frames, echo_canceller
    global _esp_frame_index, _ref_frame_index
    global _drift_correction, _esp_frames_at_last_sync, _ref_frames_at_last_sync

    body = await request.text()
    try:
        msg = json.loads(body)
    except json.JSONDecodeError:
        return web.Response(status=400, text="Invalid JSON")

    msg_type = msg.get("type", "")

    if msg_type == "offer":
        sdp = msg.get("sdp", "")
        if not sdp:
            return web.Response(status=400, text="Missing sdp")

        if source_track: source_track.stop(); source_track = None
        if pc: await pc.close()

        audio_frames = []; raw_audio_frames.clear(); ref_list.clear()
        _esp_frame_index = _ref_frame_index = 0
        _drift_correction = _esp_frames_at_last_sync = _ref_frames_at_last_sync = 0
        if echo_canceller: echo_canceller.reset()

        pc = RTCPeerConnection()

        @pc.on("connectionstatechange")
        async def on_state():
            global connected
            logger.info(f"Connection: {pc.connectionState}")
            connected = pc.connectionState == "connected"

        @pc.on("track")
        def on_track(track):
            if track.kind == "audio":
                asyncio.ensure_future(consume_audio(track))

        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="offer"))

        if enable_mic:
            source_track = MicrophoneTrack(sample_rate=48000, channels=1)
            for t in pc.getTransceivers():
                if t.kind == "audio":
                    t.direction = "sendrecv"
                    t.sender.replaceTrack(source_track)
                    logger.info("MicrophoneTrack attached")
                    break
            else:
                logger.warning("No audio transceiver found!")

            if echo_canceller is None:
                from aec import RealtimeAEC
                echo_canceller = RealtimeAEC(ref_delay_frames=0)
                logger.info(
                    f"AEC ready — delay={aec_delay_frames} frames "
                    f"({aec_delay_frames*20}ms)"
                )

        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        t = time.time() + 5.0
        while pc.iceGatheringState != "complete" and time.time() < t:
            await asyncio.sleep(0.1)

        await outgoing_queue.put(
            json.dumps({"type": "answer", "sdp": pc.localDescription.sdp}))
        return web.Response(text="OK")

    elif msg_type == "candidate":
        c = msg.get("candidate", "")
        if c and pc:
            try:
                await pc.addIceCandidate(RTCIceCandidate(
                    sdpMid=msg.get("sdpMid", "0"),
                    sdpMLineIndex=msg.get("sdpMLineIndex", 0),
                    candidate=c))
            except Exception as e:
                logger.warning(f"ICE: {e}")
        return web.Response(text="OK")

    return web.Response(status=400, text=f"Unknown: {msg_type}")


async def handle_pull(request: web.Request) -> web.Response:
    try:
        return web.Response(
            text=outgoing_queue.get_nowait(),
            content_type="application/json")
    except asyncio.QueueEmpty:
        return web.Response(status=204)


async def handle_status(request: web.Request) -> web.Response:
    state = pc.connectionState if pc else "no_peer"
    return web.Response(
        text=json.dumps({"connected": connected, "state": state}),
        content_type="application/json")


# ── WAV save — IDENTICAL to original, just with silence guard ─────────────────

def save_wav(filename, frames):
    if not frames:
        logger.info("No audio frames to save")
        return

    all_samples = np.concatenate(frames)
    if all_samples.ndim > 1:
        all_samples = all_samples[0]

    all_samples = all_samples.astype(np.float64)

    peak = np.max(np.abs(all_samples))
    logger.info(f"WAV pre-save: peak={peak:.0f}  frames={len(frames)}")

    if peak > 0:
        # GUARD: original code did 29000/peak with no cap.
        # If peak is tiny (ESP32 mic issue) this creates massive gain → noise.
        # Cap gain at 30x — enough for quiet mics, not enough to amplify noise floor.
        gain = min(29000.0 / peak, 30.0)
        all_samples = (all_samples * gain).clip(-32768, 32767)
        logger.info(f"Normalized: gain={gain:.1f}x (peak was {peak:.0f})")
        if gain > 10:
            logger.warning(
                f"High normalization gain ({gain:.1f}x) — "
                f"ESP32 mic signal is weak (peak={peak:.0f}). "
                f"Run with --diagnose to find out why."
            )
    else:
        logger.warning("All-zero signal — nothing meaningful to save")
        return

    all_samples = all_samples.astype(np.int16)
    sr = AEC_RATE if echo_canceller is not None else actual_sample_rate

    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(all_samples.tobytes())

    duration = len(all_samples) / sr
    logger.info(f"Saved {duration:.1f}s to {filename} @ {sr} Hz")


async def on_shutdown(app):
    global pc, source_track
    if source_track: source_track.stop()
    if pc: await pc.close()
    if output_file and audio_frames:
        save_wav(output_file, audio_frames)
    if raw_audio_frames:
        save_wav("_debug_raw_esp.wav", raw_audio_frames)
        logger.info("Saved raw ESP32 mic audio → _debug_raw_esp.wav")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    global outgoing_queue, output_file, enable_mic, diagnose_mode, aec_delay_frames

    parser = argparse.ArgumentParser()
    parser.add_argument("--host",        default="0.0.0.0")
    parser.add_argument("--port",        type=int, default=8080)
    parser.add_argument("--output","-o", default="recording.wav")
    parser.add_argument("--mic",         action="store_true")
    parser.add_argument("--diagnose",    action="store_true",
                        help="Print ESP32 mic diagnosis every 50 frames")
    parser.add_argument("--aec-delay",   type=int, default=18, metavar="FRAMES")
    args = parser.parse_args()

    output_file      = args.output
    enable_mic       = args.mic
    diagnose_mode    = args.diagnose
    aec_delay_frames = args.aec_delay
    outgoing_queue   = asyncio.Queue()

    app = web.Application()
    app.on_shutdown.append(on_shutdown)
    app.router.add_post("/push",  handle_push)
    app.router.add_get("/pull",   handle_pull)
    app.router.add_get("/status", handle_status)

    logger.info(f"Starting on http://{args.host}:{args.port}")
    if enable_mic:
        logger.info(
            f"Mic ENABLED — AEC active, "
            f"delay={aec_delay_frames} frames ({aec_delay_frames*20}ms)"
        )
    if diagnose_mode:
        logger.info("DIAGNOSE MODE — ESP32 mic analysis every 50 frames")

    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()