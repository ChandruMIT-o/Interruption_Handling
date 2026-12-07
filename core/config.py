from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, Field, model_validator


class ServerConfig(BaseModel):
    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    static_dir: str = Field(min_length=1)
    index_file: str = Field(min_length=1)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    max_audio_chunk_bytes: int = Field(gt=0)


class AudioConfig(BaseModel):
    sample_rate: int = Field(gt=0)
    chunk_samples: int = Field(gt=0)
    max_buffer_chunks: int = Field(ge=1)
    valid_sample_rate_chunks: dict[int, int] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_sample_rate_and_chunk(self) -> "AudioConfig":
        expected_chunk = self.valid_sample_rate_chunks.get(self.sample_rate)
        if expected_chunk is None:
            supported = sorted(self.valid_sample_rate_chunks.keys())
            raise ValueError(
                f"Unsupported sample_rate={self.sample_rate}. Supported rates: {supported}"
            )
        if self.chunk_samples != expected_chunk:
            raise ValueError(
                f"chunk_samples={self.chunk_samples} is invalid for sample_rate={self.sample_rate}; "
                f"expected {expected_chunk}"
            )
        return self


class VADConfig(BaseModel):
    probability_threshold: float = Field(ge=0.0, le=1.0)
    high_confidence_prob_threshold: float = Field(ge=0.0, le=1.0)
    min_rms_db: float = Field(ge=-120.0, le=0.0)
    snr_margin_db: float = Field(ge=0.0, le=60.0)
    mild_voice_min_rms_db: float = Field(ge=-120.0, le=0.0)
    mild_voice_snr_margin_db: float = Field(ge=0.0, le=60.0)
    noise_floor_alpha: float = Field(gt=0.0, lt=1.0)
    initial_noise_floor_db: float = Field(ge=-120.0, le=0.0)
    noise_floor_min_db: float = Field(ge=-120.0, le=0.0)
    noise_floor_max_db: float = Field(ge=-120.0, le=0.0)
    noise_update_prob_threshold: float = Field(ge=0.0, le=1.0)
    rms_epsilon: float = Field(gt=0.0)
    silence_rms_db: float = Field(ge=-140.0, le=0.0)

    @model_validator(mode="after")
    def validate_noise_bounds(self) -> "VADConfig":
        if self.high_confidence_prob_threshold < self.probability_threshold:
            raise ValueError(
                f"high_confidence_prob_threshold ({self.high_confidence_prob_threshold}) must be >= "
                f"probability_threshold ({self.probability_threshold})"
            )
        if self.noise_floor_min_db >= self.noise_floor_max_db:
            raise ValueError(
                f"noise_floor_min_db ({self.noise_floor_min_db}) must be < "
                f"noise_floor_max_db ({self.noise_floor_max_db})"
            )
        if not (self.noise_floor_min_db <= self.initial_noise_floor_db <= self.noise_floor_max_db):
            raise ValueError(
                f"initial_noise_floor_db ({self.initial_noise_floor_db}) must be between "
                f"noise_floor_min_db ({self.noise_floor_min_db}) and "
                f"noise_floor_max_db ({self.noise_floor_max_db})"
            )
        return self


class InterruptionPolicyConfig(BaseModel):
    min_speech_ms: int = Field(gt=0)
    speech_hangover_frames: int = Field(ge=0)
    soft_duck_timeout_ms: int = Field(gt=0)
    min_duck_speech_ratio: float = Field(ge=0.0, le=1.0)
    min_duck_speech_bursts: int = Field(ge=1)
    require_transcript_for_interrupt: bool
    classifier_timeout_ms: int = Field(gt=0)
    max_concurrent_classifications: int = Field(ge=1)
    allow_backchannel_resume: bool


class ClassifierLabels(BaseModel):
    interrupt: str = Field(min_length=1)
    backchannel: str = Field(min_length=1)


class FastPathConfig(BaseModel):
    enabled: bool
    confidence: float = Field(ge=0.0, le=1.0)
    interrupt_min_words: int = Field(ge=1)
    backchannel_phrases: list[str]
    interrupt_keywords: list[str]


class ClassifierConfig(BaseModel):
    backend: Literal["fast_path", "zero_shot", "hybrid"]
    fallback_on_missing_model: bool
    model_name: str = Field(min_length=1)
    device: int = Field(ge=-1)
    confidence_threshold: float = Field(ge=0.0, le=1.0)
    max_input_chars: int = Field(ge=1)
    cache_size: int = Field(ge=0)
    labels: ClassifierLabels
    fast_path: FastPathConfig


class UITranscriptPreset(BaseModel):
    label: str = Field(min_length=1)
    text: str = Field(min_length=1)
    kind: Literal["backchannel", "interrupt"]


class UIConfig(BaseModel):
    tts_rate: float = Field(gt=0.1, le=3.0)
    max_log_entries: int = Field(ge=10)
    auto_resume_delay_ms: int = Field(ge=0)
    stt_lang: str = Field(min_length=2)
    sample_agent_prompt: str = Field(min_length=1)
    test_transcripts: list[UITranscriptPreset]


class ServiceConfig(BaseModel):
    server: ServerConfig
    audio: AudioConfig
    vad: VADConfig
    interruption: InterruptionPolicyConfig
    classifier: ClassifierConfig
    ui: UIConfig

    @classmethod
    def from_yaml(cls, path: str | Path = "config.yaml") -> "ServiceConfig":
        cfg_path = Path(path)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {cfg_path.resolve()}")
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, dict):
            raise ValueError(f"Configuration file {cfg_path} must contain a YAML mapping")
        return cls.model_validate(raw)
