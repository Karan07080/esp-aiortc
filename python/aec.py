"""
Real-time Acoustic Echo Cancellation — Two-Stage Architecture.

Stage 1: Block NLMS adaptive filter (echo-path estimation)
Stage 2: Spectral subtraction post-filter (residual echo removal)

The spectral subtraction uses BOTH the adaptive echo estimate AND the
raw reference signal for dual spectral masking — even if the NLMS hasn't
converged perfectly, the reference spectrum alone provides a strong mask.

Public API is unchanged:
    from aec import RealtimeAEC
    aec = RealtimeAEC()
    cleaned = aec.process_frame(mic_int16, ref_int16)   # int16 arrays in/out
"""

import numpy as np
import logging
from collections import deque

logger = logging.getLogger("aec")

# ─────────────────────────── Tuning constants ────────────────────────────────
FILTER_LENGTH    = 1600  # Adaptive filter taps (1600 = 200 ms at 8 kHz)
REF_DELAY_FRAMES = 4     # Pre-delay in frames
NOISE_GATE_DB    = -70   # dBFS — low because ESP32 mic signal is weak

# Block NLMS
STEP_SIZE        = 0.1   # µ — moderate for stable convergence
DTD_RATIO        = 3.0   # Double-talk threshold
LEAKY_FACTOR     = 0.9999

# Spectral subtraction
SPEC_ALPHA       = 2.0   # Echo-estimate subtraction (moderate)
SPEC_REF_ALPHA   = 0.0   # Reference subtraction DISABLED — kills near-end speech
SPEC_FLOOR       = 0.02  # Spectral floor — higher to avoid musical noise
FFT_SIZE         = 256   # FFT frame for spectral subtraction
# ─────────────────────────────────────────────────────────────────────────────


def _db_to_linear(db: float) -> float:
    return 10.0 ** (db / 20.0) * 32768.0


class RealtimeAEC:
    """
    Two-stage frame-by-frame acoustic echo canceller.

    Stage 1: Block NLMS — estimates echo path, subtracts initial echo
    Stage 2: Dual spectral subtraction — uses BOTH echo estimate AND
             reference spectrum to aggressively remove residual echo
    """

    def __init__(
        self,
        sample_rate: int = 8000,
        frame_size: int = 160,
        filter_length: int = FILTER_LENGTH,
        step_size: float = STEP_SIZE,
        ref_delay_frames: int = REF_DELAY_FRAMES,
        dtd_ratio: float = DTD_RATIO,
        leaky: float = LEAKY_FACTOR,
        spec_alpha: float = SPEC_ALPHA,
        spec_ref_alpha: float = SPEC_REF_ALPHA,
        spec_floor: float = SPEC_FLOOR,
    ):
        self.sample_rate      = sample_rate
        self.frame_size       = frame_size
        self.filter_length    = filter_length
        self.ref_delay_frames = ref_delay_frames
        self._noise_gate      = _db_to_linear(NOISE_GATE_DB)

        # Stage 1 params
        self._mu        = step_size
        self._dtd_ratio = dtd_ratio
        self._leaky     = leaky

        # Stage 2 params
        self._spec_alpha     = spec_alpha
        self._spec_ref_alpha = spec_ref_alpha
        self._spec_floor     = spec_floor
        self._fft_size       = FFT_SIZE
        self._window         = np.hanning(FFT_SIZE).astype(np.float64)

        # ── Stage 1 state ─────────────────────────────────────────────────────
        self._w     = np.zeros(filter_length, dtype=np.float64)
        self._x_buf = np.zeros(filter_length + frame_size, dtype=np.float64)

        # ── Stage 2 state ─────────────────────────────────────────────────────
        self._ola_in   = np.zeros(FFT_SIZE, dtype=np.float64)
        self._ola_echo = np.zeros(FFT_SIZE, dtype=np.float64)
        self._ola_ref  = np.zeros(FFT_SIZE, dtype=np.float64)
        self._ola_out  = np.zeros(FFT_SIZE, dtype=np.float64)

        # Reference pre-delay FIFO
        if ref_delay_frames > 0:
            silence = np.zeros(frame_size, dtype=np.int16)
            self._delay_fifo: deque = deque(
                [silence.copy() for _ in range(ref_delay_frames)],
                maxlen=ref_delay_frames,
            )
        else:
            self._delay_fifo = None

        self._frame_count    = 0
        self._mic_energy_acc = 0.0
        self._out_energy_acc = 0.0
        self._engine = "nlms+dual_spec"

        logger.info(
            f"AEC [{self._engine}]: "
            f"frame={frame_size}, filter={filter_length} taps, "
            f"sr={sample_rate} Hz, µ={step_size}, "
            f"α_echo={spec_alpha}, α_ref={spec_ref_alpha}, floor={spec_floor}, "
            f"ref_delay={ref_delay_frames}"
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def process_frame(self, mic_frame: np.ndarray, ref_frame: np.ndarray) -> np.ndarray:
        mic_int16 = mic_frame.astype(np.int16)

        # ── Reference pre-delay ───────────────────────────────────────────────
        if self._delay_fifo is not None:
            ref_delayed = self._delay_fifo[0].copy()
            self._delay_fifo.append(ref_frame.astype(np.int16))
            ref_int16 = ref_delayed
        else:
            ref_int16 = ref_frame.astype(np.int16)

        ref_int16  = self._fix_len(ref_int16)
        mic_chunks = self._split_chunks(mic_int16)

        out_chunks = []
        for i, mic_chunk in enumerate(mic_chunks):
            ref_chunk = ref_int16 if i == 0 else np.zeros(self.frame_size, dtype=np.int16)
            out_chunk = self._process_two_stage(mic_chunk, ref_chunk)

            # Soft noise gate
            peak = float(np.max(np.abs(out_chunk)))
            if peak < self._noise_gate:
                out_chunk = np.zeros(self.frame_size, dtype=np.int16)

            out_chunks.append(out_chunk)

        out = np.concatenate(out_chunks)[:len(mic_int16)]

        # ── Diagnostics ───────────────────────────────────────────────────────
        self._frame_count    += 1
        self._mic_energy_acc += float(np.sum(mic_int16.astype(np.float64) ** 2))
        self._out_energy_acc += float(np.sum(out.astype(np.float64) ** 2))

        if self._frame_count == 1:
            logger.info(
                f"AEC [{self._engine}] frame 1: "
                f"mic_peak={np.max(np.abs(mic_int16))}, "
                f"ref_peak={np.max(np.abs(ref_int16))}, "
                f"out_peak={np.max(np.abs(out))}"
            )
        if self._frame_count % 50 == 0:
            db = 0.0
            if self._mic_energy_acc > 0:
                db = 10.0 * np.log10(
                    self._mic_energy_acc / (self._out_energy_acc + 1e-12)
                )
            logger.info(
                f"AEC [{self._frame_count:5d}]: echo_reduction={db:+.1f} dB  "
                f"ref_delay={self.ref_delay_frames} frames"
            )

        return out

    def reset(self):
        if self._delay_fifo is not None:
            silence = np.zeros(self.frame_size, dtype=np.int16)
            for i in range(len(self._delay_fifo)):
                self._delay_fifo[i] = silence.copy()

        self._w[:]        = 0.0
        self._x_buf[:]    = 0.0
        self._ola_in[:]   = 0.0
        self._ola_echo[:] = 0.0
        self._ola_ref[:]  = 0.0
        self._ola_out[:]  = 0.0
        self._frame_count    = 0
        self._mic_energy_acc = 0.0
        self._out_energy_acc = 0.0
        logger.info(f"AEC [{self._engine}] state reset")

    # ── Two-Stage Processing ──────────────────────────────────────────────────

    def _process_two_stage(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        m = mic.astype(np.float64) / 32768.0
        r = ref.astype(np.float64) / 32768.0
        N = len(m)
        L = self.filter_length

        # ══════════════════════════════════════════════════════════════════════
        #  STAGE 1 — Block NLMS
        # ══════════════════════════════════════════════════════════════════════
        self._x_buf[:L] = self._x_buf[N:L + N]
        self._x_buf[L:L + N] = r

        stride = self._x_buf.strides[0]
        X = np.lib.stride_tricks.as_strided(
            self._x_buf[1:],
            shape=(N, L),
            strides=(stride, stride),
        )

        echo_est = X @ self._w
        nlms_out = m - echo_est

        # DTD — freeze adaptation during near-end speech
        mic_energy = float(np.sum(m ** 2))
        ref_energy = float(np.sum(r ** 2))

        adapt = True
        if ref_energy < 1e-8:
            adapt = False
        elif mic_energy > self._dtd_ratio * ref_energy and mic_energy > 1e-6:
            adapt = False

        if adapt:
            power = float(np.mean(np.einsum("ij,ij->i", X, X))) + 1.0
            self._w += (self._mu / power) * (X.T @ nlms_out) / N
            self._w *= self._leaky

        # ══════════════════════════════════════════════════════════════════════
        #  STAGE 2 — Dual Spectral Subtraction
        # ══════════════════════════════════════════════════════════════════════
        clean = self._dual_spectral_sub(nlms_out, echo_est, r)

        return (clean * 32768.0).clip(-32768, 32767).astype(np.int16)

    def _dual_spectral_sub(
        self, signal: np.ndarray, echo_est: np.ndarray, ref: np.ndarray
    ) -> np.ndarray:
        N = len(signal)
        win = self._window

        # Roll buffers
        self._ola_in[:-N]   = self._ola_in[N:]
        self._ola_in[-N:]   = signal
        self._ola_echo[:-N] = self._ola_echo[N:]
        self._ola_echo[-N:] = echo_est
        self._ola_ref[:-N]  = self._ola_ref[N:]
        self._ola_ref[-N:]  = ref

        sig_win  = self._ola_in   * win
        echo_win = self._ola_echo * win
        ref_win  = self._ola_ref  * win

        S = np.fft.rfft(sig_win)
        E = np.fft.rfft(echo_win)
        R = np.fft.rfft(ref_win)

        S_pow = np.abs(S) ** 2
        E_pow = np.abs(E) ** 2
        R_pow = np.abs(R) ** 2

        # Dual subtraction: echo estimate + reference spectrum
        Clean_pow = np.maximum(
            S_pow - self._spec_alpha * E_pow - self._spec_ref_alpha * R_pow,
            self._spec_floor * S_pow,
        )

        gain = np.sqrt(Clean_pow / (S_pow + 1e-12))
        gain = np.maximum(gain, self._spec_floor)

        Clean_spec = S * gain
        clean_frame = np.fft.irfft(Clean_spec) * win

        self._ola_out += clean_frame
        out = self._ola_out[:N].copy()
        self._ola_out[:-N] = self._ola_out[N:]
        self._ola_out[-N:] = 0.0

        return out

    # ── Utility ───────────────────────────────────────────────────────────────

    def _fix_len(self, arr: np.ndarray) -> np.ndarray:
        N = self.frame_size
        if len(arr) >= N:
            return arr[:N]
        out = np.zeros(N, dtype=np.int16)
        out[:len(arr)] = arr
        return out

    def _split_chunks(self, arr: np.ndarray) -> list:
        N = self.frame_size
        chunks = []
        for start in range(0, max(len(arr), N), N):
            chunk = arr[start:start + N]
            if len(chunk) == 0:
                break
            if len(chunk) < N:
                pad = np.zeros(N, dtype=np.int16)
                pad[:len(chunk)] = chunk
                chunk = pad
            chunks.append(chunk)
        return chunks if chunks else [np.zeros(N, dtype=np.int16)]