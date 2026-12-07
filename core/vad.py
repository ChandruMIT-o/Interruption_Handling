from dataclasses import dataclass
import logging
import time
import numpy as np
from silero_vad_lite import SileroVAD

from .config import AudioConfig, VADConfig

logger = logging.getLogger(__name__)

_FLOAT32_ITEMSIZE = np.dtype(np.float32).itemsize


@dataclass(frozen=True, slots=True)
class VADFrame:
    is_speech: bool
    prob: float
    rms_db: float
    snr_db: float
    noise_floor_db: float
    latency_ms: float

    def to_dict(self) -> dict:
        return {
            "is_speech": self.is_speech,
            "prob": round(self.prob, 4),
            "rms_db": round(self.rms_db, 2),
            "snr_db": round(self.snr_db, 2),
            "noise_floor_db": round(self.noise_floor_db, 2),
            "latency_ms": round(self.latency_ms, 3),
        }


class AdaptiveStreamingVAD:
    """Streaming Silero VAD with clamped adaptive noise-floor and SNR gating."""

    def __init__(self, audio_cfg: AudioConfig, vad_cfg: VADConfig):
        self.audio_cfg = audio_cfg
        self.vad_cfg = vad_cfg
        self._vad = SileroVAD(audio_cfg.sample_rate)
        self._chunk_bytes = audio_cfg.chunk_samples * _FLOAT32_ITEMSIZE
        self._max_buffer_bytes = self._chunk_bytes * audio_cfg.max_buffer_chunks
        self._buffer = bytearray()
        self.noise_floor_db: float = vad_cfg.initial_noise_floor_db

    def reset(self) -> None:
        self._vad.reset()
        self._buffer.clear()
        self.noise_floor_db = self.vad_cfg.initial_noise_floor_db

    def _rms_db(self, chunk: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(chunk)) + self.vad_cfg.rms_epsilon))
        return 20.0 * float(np.log10(rms))

    def process_pcm_bytes(self, pcm_f32_bytes: bytes) -> list[VADFrame]:
        if not pcm_f32_bytes:
            return []
        if len(pcm_f32_bytes) % _FLOAT32_ITEMSIZE != 0:
            raise ValueError(
                f"PCM float32 buffer size ({len(pcm_f32_bytes)}) must be a multiple of {_FLOAT32_ITEMSIZE}"
            )

        self._buffer.extend(pcm_f32_bytes)
        if len(self._buffer) > self._max_buffer_bytes:
            overflow = len(self._buffer) - self._max_buffer_bytes
            # Keep sample-aligned tail to bound real-time latency
            drop_bytes = overflow - (overflow % _FLOAT32_ITEMSIZE)
            if drop_bytes > 0:
                del self._buffer[:drop_bytes]
                logger.warning("VAD buffer overflow: dropped %d bytes to preserve low latency", drop_bytes)

        results: list[VADFrame] = []
        chunk_bytes = self._chunk_bytes
        offset = 0
        total_len = len(self._buffer)

        while total_len - offset >= chunk_bytes:
            t0 = time.perf_counter()
            raw_chunk = bytes(self._buffer[offset : offset + chunk_bytes])
            offset += chunk_bytes

            chunk = np.frombuffer(raw_chunk, dtype=np.float32)
            if not np.all(np.isfinite(chunk)):
                chunk = np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0)
                raw_chunk = chunk.tobytes()

            rms_db = self._rms_db(chunk)
            prob = float(self._vad.process(raw_chunk))

            if prob < self.vad_cfg.noise_update_prob_threshold:
                alpha = self.vad_cfg.noise_floor_alpha
                updated_floor = alpha * self.noise_floor_db + (1.0 - alpha) * rms_db
                self.noise_floor_db = max(
                    self.vad_cfg.noise_floor_min_db,
                    min(self.vad_cfg.noise_floor_max_db, updated_floor),
                )

            snr_db = rms_db - self.noise_floor_db
            standard_gate = (
                prob >= self.vad_cfg.probability_threshold
                and rms_db >= self.vad_cfg.min_rms_db
                and snr_db >= self.vad_cfg.snr_margin_db
            )
            mild_voice_gate = (
                prob >= self.vad_cfg.high_confidence_prob_threshold
                and rms_db >= self.vad_cfg.mild_voice_min_rms_db
                and snr_db >= self.vad_cfg.mild_voice_snr_margin_db
            )
            is_speech = standard_gate or mild_voice_gate
            latency_ms = (time.perf_counter() - t0) * 1000.0

            results.append(
                VADFrame(
                    is_speech=is_speech,
                    prob=prob,
                    rms_db=rms_db,
                    snr_db=snr_db,
                    noise_floor_db=self.noise_floor_db,
                    latency_ms=latency_ms,
                )
            )

        if offset > 0:
            del self._buffer[:offset]

        return results
