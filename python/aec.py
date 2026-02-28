"""
Real-time Acoustic Echo Cancellation — speexdsp wrapper.

Uses the Speex echo canceller (same engine as used in Zoom, Signal, etc.)
for production-quality, fast-converging echo cancellation.

Public API is unchanged from the previous NLMS version:
    from aec import RealtimeAEC
    aec = RealtimeAEC()
    cleaned = aec.process_frame(mic_int16, ref_int16)   # int16 arrays in/out

Reference signal flow:
    Python mic (48 kHz) → MicrophoneTrack → WebRTC → ESP32 speaker
                             ↓ (downsampled to 8 kHz, stored in ref_deque)
    ESP32 mic (8 kHz) → WebRTC → Python → process_frame(mic, ref) → WAV

The `ref_delay_frames` FIFO pre-delays the reference by the estimated
round-trip latency so that the filter sees the echo and its cause aligned
in time.  Tune `--aec-delay FRAMES` on the command line (1 frame = 20 ms).
"""

import numpy as np
import logging
from collections import deque

try:
    from speexdsp import EchoCanceller
    _SPEEX_OK = True
except ImportError:
    _SPEEX_OK = False

logger = logging.getLogger("aec")

# ─────────────────────────── Tuning constants ────────────────────────────────
FILTER_MS        = 200    # Echo tail length in ms (speex filter_length = samples)
REF_DELAY_FRAMES = 8      # Pre-delay on reference path  (1 frame = 20 ms @ 8 kHz)
#                           Tune this to match your actual round-trip latency.
#                           If echo is still audible, increase by 2–3 until it drops.
# ─────────────────────────────────────────────────────────────────────────────


class RealtimeAEC:
    """
    Frame-by-frame acoustic echo canceller.

    Primary engine  : Speex echo canceller (speexdsp library)
    Fallback engine : NLMS adaptive filter (pure numpy — slower convergence)

    Both engines accept/return int16 numpy arrays.
    """

    def __init__(
        self,
        sample_rate: int = 8000,
        frame_size: int = 160,
        filter_ms: int = FILTER_MS,
        ref_delay_frames: int = REF_DELAY_FRAMES,
        # NLMS fallback params (ignored when speexdsp is available)
        filter_length: int = 800,
        step_size: float = 0.3,
    ):
        self.sample_rate    = sample_rate
        self.frame_size     = frame_size
        self.ref_delay_frames = ref_delay_frames

        # Reference pre-delay FIFO
        if ref_delay_frames > 0:
            self._delay_fifo: deque = deque(
                [bytes(frame_size * 2)] * ref_delay_frames,
                maxlen=ref_delay_frames,
            )
        else:
            self._delay_fifo = None

        # Diagnostics
        self._frame_count       = 0
        self._mic_energy_acc    = 0.0
        self._out_energy_acc    = 0.0

        # --- Initialise the chosen engine ---
        if _SPEEX_OK:
            filter_len_samples = int(sample_rate * filter_ms / 1000)
            self._ec = EchoCanceller.create(frame_size, filter_len_samples, sample_rate)
            self._engine = "speexdsp"
            logger.info(
                f"Speex AEC: frame={frame_size} smp, "
                f"filter={filter_len_samples} smp ({filter_ms} ms), "
                f"sr={sample_rate} Hz, "
                f"ref_delay={ref_delay_frames} frames "
                f"({ref_delay_frames * frame_size * 1000 // sample_rate} ms)"
            )
        else:
            logger.warning(
                "speexdsp not found — falling back to NLMS AEC.  "
                "Install with:  pip install speexdsp"
            )
            self._engine = "nlms"
            self._L  = filter_length
            self._mu = step_size
            self._w     = np.zeros(filter_length, dtype=np.float64)
            self._x_buf = np.zeros(filter_length + frame_size, dtype=np.float64)
            logger.info(
                f"NLMS AEC: L={filter_length}, µ={step_size}, sr={sample_rate}"
            )

    # ── Public API ────────────────────────────────────────────────────────────

    def process_frame(self, mic_frame: np.ndarray, ref_frame: np.ndarray) -> np.ndarray:
        """
        Cancel echo from one frame.

        Parameters
        ----------
        mic_frame : int16 ndarray, shape (N,)
            Audio from the ESP32 mic (contains echo of ref_frame).
        ref_frame : int16 ndarray, shape (N,)
            Reference = audio that Python's mic captured and sent to ESP32
            speaker (already downsampled to self.sample_rate).

        Returns
        -------
        int16 ndarray, shape (N,)
            Echo-cancelled audio.
        """
        N = len(mic_frame)

        # --- Apply reference pre-delay (FIFO) --------------------------------
        if self._delay_fifo is not None:
            ref_bytes_delayed = self._delay_fifo[0]          # oldest
            self._delay_fifo.append(ref_frame.astype(np.int16).tobytes())
            ref_int16 = np.frombuffer(ref_bytes_delayed, dtype=np.int16)
        else:
            ref_int16 = ref_frame.astype(np.int16)

        mic_int16 = mic_frame.astype(np.int16)

        # --- Echo cancellation -----------------------------------------------
        if self._engine == "speexdsp":
            out = self._process_speex(mic_int16, ref_int16)
        else:
            out = self._process_nlms(mic_int16, ref_int16)

        # --- Diagnostics -----------------------------------------------------
        self._frame_count += 1
        mic_e = float(np.sum(mic_int16.astype(np.float64) ** 2))
        out_e = float(np.sum(out.astype(np.float64) ** 2))
        self._mic_energy_acc += mic_e
        self._out_energy_acc += out_e

        if self._frame_count == 1:
            logger.info(
                f"AEC [{self._engine}] frame 1: "
                f"mic_peak={np.max(np.abs(mic_int16))}, "
                f"ref_peak={np.max(np.abs(ref_int16))}, "
                f"out_peak={np.max(np.abs(out))}"
            )

        if self._frame_count % 50 == 0:
            if self._mic_energy_acc > 0:
                db = 10.0 * np.log10(
                    self._mic_energy_acc / (self._out_energy_acc + 1e-12)
                )
            else:
                db = 0.0
            logger.info(
                f"AEC [{self._frame_count:5d}]: echo_reduction={db:+.1f} dB"
            )

        return out

    def reset(self):
        """Reset all state (call on new WebRTC connection)."""
        if self._delay_fifo is not None:
            for i in range(len(self._delay_fifo)):
                self._delay_fifo[i] = bytes(self.frame_size * 2)

        if self._engine == "speexdsp":
            # Re-create the Speex canceller — it has no reset() method
            from speexdsp import EchoCanceller
            filter_len = int(self.sample_rate * FILTER_MS / 1000)
            self._ec = EchoCanceller.create(self.frame_size, filter_len, self.sample_rate)
        else:
            self._w[:]     = 0.0
            self._x_buf[:] = 0.0

        self._frame_count    = 0
        self._mic_energy_acc = 0.0
        self._out_energy_acc = 0.0
        logger.info(f"AEC [{self._engine}] state reset")

    # ── Private helpers ───────────────────────────────────────────────────────

    def _process_speex(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """Run one frame through the Speex echo canceller."""
        out_bytes = self._ec.process(mic.tobytes(), ref.tobytes())
        return np.frombuffer(out_bytes, dtype=np.int16).copy()

    def _process_nlms(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """NLMS fallback — block update, pure numpy."""
        N  = len(mic)
        m  = mic.astype(np.float64) / 32768.0
        r  = ref.astype(np.float64) / 32768.0

        # Shift reference buffer and insert new block
        self._x_buf[:self._L] = self._x_buf[N:self._L + N]
        self._x_buf[self._L:] = r

        # Build sliding reference matrix X (N × L)
        stride = self._x_buf.strides[0]
        X = np.lib.stride_tricks.as_strided(
            self._x_buf[1:],
            shape=(N, self._L),
            strides=(stride, stride),
        )

        # Block prediction → error → one NLMS update
        y   = X @ self._w
        e   = np.clip(m - y, -1.0, 1.0)
        row_power = np.einsum('ij,ij->i', X, X)
        power = float(np.mean(row_power)) + 1.0
        self._w += (self._mu / power) * (X.T @ e) / N

        return (e * 32768.0).clip(-32768, 32767).astype(np.int16)
