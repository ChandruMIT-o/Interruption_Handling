from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
import logging
import re
import threading
import time

from .config import ClassifierConfig

logger = logging.getLogger(__name__)

_PUNCT_RE = re.compile(r"[^\w\s'-]+")
_WS_RE = re.compile(r"\s+")


class TranscriptDecision(str, Enum):
    IGNORE_BACKCHANNEL = "ignore_backchannel"
    HARD_INTERRUPT = "hard_interrupt"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True, slots=True)
class ClassificationResult:
    decision: TranscriptDecision
    confidence: float
    source: str
    latency_ms: float


def normalize_transcript(text: str, max_chars: int) -> str:
    trimmed = text.strip()[:max_chars].lower()
    cleaned = _PUNCT_RE.sub(" ", trimmed)
    return _WS_RE.sub(" ", cleaned).strip()


class BaseInterruptionClassifier(ABC):
    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Identifier for the active classifier backend."""

    @abstractmethod
    def evaluate(self, transcript: str) -> ClassificationResult:
        """Classify an interim or final transcript into an interruption decision."""

    def warmup(self) -> None:
        """Optional model warmup hook invoked at service startup."""


class FastPathClassifier(BaseInterruptionClassifier):
    """Sub-millisecond config-driven lexicon and heuristic classifier."""

    def __init__(self, cfg: ClassifierConfig):
        self.cfg = cfg
        fp = cfg.fast_path
        self._backchannels = {
            normalize_transcript(p, cfg.max_input_chars)
            for p in fp.backchannel_phrases
            if p.strip()
        }
        self._interrupt_patterns = [
            re.compile(rf"\b{re.escape(normalize_transcript(kw, cfg.max_input_chars))}\b")
            for kw in fp.interrupt_keywords
            if kw.strip()
        ]

    @property
    def backend_name(self) -> str:
        return "fast_path"

    def evaluate(self, transcript: str) -> ClassificationResult:
        t0 = time.perf_counter()
        normalized = normalize_transcript(transcript, self.cfg.max_input_chars)
        if not normalized:
            return ClassificationResult(
                decision=TranscriptDecision.UNCERTAIN,
                confidence=0.0,
                source=self.backend_name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        fp = self.cfg.fast_path
        # Check interrupt intent before backchannels so phrases like "yeah wait a second" interrupt.
        for pattern in self._interrupt_patterns:
            if pattern.search(normalized):
                return ClassificationResult(
                    decision=TranscriptDecision.HARD_INTERRUPT,
                    confidence=fp.confidence,
                    source="fast_path:keyword",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        if normalized in self._backchannels:
            return ClassificationResult(
                decision=TranscriptDecision.IGNORE_BACKCHANNEL,
                confidence=fp.confidence,
                source="fast_path:backchannel",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        words = normalized.split()
        if len(words) >= fp.interrupt_min_words:
            return ClassificationResult(
                decision=TranscriptDecision.HARD_INTERRUPT,
                confidence=fp.confidence,
                source="fast_path:word_count",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        return ClassificationResult(
            decision=TranscriptDecision.UNCERTAIN,
            confidence=0.0,
            source=self.backend_name,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


class ZeroShotSemanticClassifier(BaseInterruptionClassifier):
    """Thread-safe, cached zero-shot NLI classifier using HuggingFace transformers."""

    def __init__(self, cfg: ClassifierConfig):
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError(
                "ZeroShotSemanticClassifier requires 'transformers' and 'torch' to be installed."
            ) from exc

        self.cfg = cfg
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[TranscriptDecision, float]] = OrderedDict()
        self._pipe = pipeline(
            "zero-shot-classification",
            model=cfg.model_name,
            device=cfg.device,
        )
        self._candidate_labels = [cfg.labels.interrupt, cfg.labels.backchannel]

    @property
    def backend_name(self) -> str:
        return "zero_shot"

    def warmup(self) -> None:
        self.evaluate(self.cfg.labels.backchannel)

    def _get_cached(self, key: str) -> tuple[TranscriptDecision, float] | None:
        if self.cfg.cache_size == 0:
            return None
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
            return cached

    def _put_cached(self, key: str, value: tuple[TranscriptDecision, float]) -> None:
        if self.cfg.cache_size == 0:
            return
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self.cfg.cache_size:
                self._cache.popitem(last=False)

    def evaluate(self, transcript: str) -> ClassificationResult:
        t0 = time.perf_counter()
        text = normalize_transcript(transcript, self.cfg.max_input_chars)
        if not text:
            return ClassificationResult(
                decision=TranscriptDecision.UNCERTAIN,
                confidence=0.0,
                source=self.backend_name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        cached = self._get_cached(text)
        if cached is not None:
            decision, score = cached
            return ClassificationResult(
                decision=decision,
                confidence=score,
                source="zero_shot:cache",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        with self._lock:
            result = self._pipe(
                text,
                candidate_labels=self._candidate_labels,
                multi_label=False,
            )

        top_label = result["labels"][0]
        top_score = float(result["scores"][0])

        if top_score < self.cfg.confidence_threshold:
            decision = TranscriptDecision.UNCERTAIN
        elif top_label == self.cfg.labels.interrupt:
            decision = TranscriptDecision.HARD_INTERRUPT
        else:
            decision = TranscriptDecision.IGNORE_BACKCHANNEL

        self._put_cached(text, (decision, top_score))
        return ClassificationResult(
            decision=decision,
            confidence=top_score,
            source=self.backend_name,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )


class HybridInterruptionClassifier(BaseInterruptionClassifier):
    """Low-latency fast-path classifier with optional semantic NLI fallback."""

    def __init__(self, cfg: ClassifierConfig):
        self.cfg = cfg
        self._fast_path = FastPathClassifier(cfg) if cfg.fast_path.enabled else None
        self._semantic: ZeroShotSemanticClassifier | None = None

        try:
            self._semantic = ZeroShotSemanticClassifier(cfg)
        except Exception as exc:
            if not cfg.fallback_on_missing_model:
                raise
            logger.warning(
                "Semantic model '%s' unavailable (%s); running in fast_path-only mode.",
                cfg.model_name,
                exc,
            )

    @property
    def backend_name(self) -> str:
        return "hybrid" if self._semantic is not None else "hybrid(fast_path_only)"

    def warmup(self) -> None:
        if self._semantic is not None:
            self._semantic.warmup()

    def evaluate(self, transcript: str) -> ClassificationResult:
        if self._fast_path is not None:
            fast_res = self._fast_path.evaluate(transcript)
            if fast_res.decision != TranscriptDecision.UNCERTAIN:
                return fast_res

        if self._semantic is not None:
            return self._semantic.evaluate(transcript)

        return ClassificationResult(
            decision=TranscriptDecision.UNCERTAIN,
            confidence=0.0,
            source=self.backend_name,
            latency_ms=0.0,
        )


def create_classifier(cfg: ClassifierConfig) -> BaseInterruptionClassifier:
    if cfg.backend == "fast_path":
        return FastPathClassifier(cfg)
    if cfg.backend == "zero_shot":
        return ZeroShotSemanticClassifier(cfg)
    if cfg.backend == "hybrid":
        return HybridInterruptionClassifier(cfg)
    raise ValueError(f"Unsupported classifier backend: {cfg.backend}")
