import asyncio
from enum import Enum
import logging
import time
from typing import Awaitable, Callable

from .classifier import BaseInterruptionClassifier, ClassificationResult, TranscriptDecision
from .config import ServiceConfig
from .vad import AdaptiveStreamingVAD, VADFrame

logger = logging.getLogger(__name__)


class AgentState(str, Enum):
    IDLE = "IDLE"
    SPEAKING = "SPEAKING"
    DUCKING = "DUCKING"
    LISTENING = "LISTENING"


EventCallback = Callable[[dict], Awaitable[None]]


class InterruptionManager:
    """Thread/async-safe duplex interruption state machine."""

    def __init__(
        self,
        config: ServiceConfig,
        classifier: BaseInterruptionClassifier,
        on_event: EventCallback,
        session_id: str = "default",
    ):
        self.config = config
        self.classifier = classifier
        self.on_event = on_event
        self.session_id = session_id
        self.vad = AdaptiveStreamingVAD(config.audio, config.vad)

        self.state = AgentState.IDLE
        self._state_lock = asyncio.Lock()
        self._classifier_sem = asyncio.Semaphore(
            config.interruption.max_concurrent_classifications
        )

        self._turn_id: int = 0
        self._transcript_seq: int = 0
        self._speech_frames: int = 0
        self._non_speech_hangover: int = 0
        self._speech_onset_ts: float | None = None
        self._duck_total_frames: int = 0
        self._duck_speech_frames: int = 0
        self._duck_speech_bursts: int = 0
        self._duck_in_speech: bool = False
        self._duck_task: asyncio.Task | None = None
        self._closed: bool = False

    async def _emit(self, events: list[dict]) -> None:
        for event in events:
            try:
                await self.on_event(event)
            except Exception:
                logger.exception(
                    "[%s] Failed to emit event %s", self.session_id, event.get("type")
                )

    def _transition_locked(
        self, new_state: AgentState, reason: str, extra: dict | None = None
    ) -> list[dict]:
        if self.state == new_state:
            return []
        prev = self.state
        self.state = new_state
        payload: dict = {
            "type": "state",
            "state": new_state.value,
            "previous_state": prev.value,
            "reason": reason,
            "turn_id": self._turn_id,
        }
        if extra:
            payload.update(extra)
        logger.info(
            "[%s] State %s -> %s (%s)",
            self.session_id,
            prev.value,
            new_state.value,
            reason,
        )
        return [payload]

    async def start_agent_speaking(self) -> None:
        async with self._state_lock:
            self._turn_id += 1
            self._transcript_seq = 0
            self._reset_counters_locked()
            self._cancel_duck_timer_locked()
            events = self._transition_locked(AgentState.SPEAKING, "agent_started")
        await self._emit(events)

    async def stop_agent_speaking(self) -> None:
        async with self._state_lock:
            self._turn_id += 1
            self._reset_counters_locked()
            self._cancel_duck_timer_locked()
            events = self._transition_locked(AgentState.IDLE, "agent_finished")
        await self._emit(events)

    async def reset_to_idle(self, reason: str = "reset") -> None:
        async with self._state_lock:
            self._turn_id += 1
            self._transcript_seq = 0
            self._reset_counters_locked()
            self._cancel_duck_timer_locked()
            self.vad.reset()
            events = self._transition_locked(AgentState.IDLE, reason)
        await self._emit(events)

    async def close(self) -> None:
        async with self._state_lock:
            self._closed = True
            self._turn_id += 1
            self._cancel_duck_timer_locked()
            self.vad.reset()

    async def process_audio(self, pcm_f32_bytes: bytes) -> dict:
        frames: list[VADFrame] = self.vad.process_pcm_bytes(pcm_f32_bytes)
        if not frames:
            return {
                "is_speech": False,
                "prob": 0.0,
                "rms_db": round(self.config.vad.silence_rms_db, 2),
                "snr_db": 0.0,
                "noise_floor_db": round(self.vad.noise_floor_db, 2),
                "latency_ms": 0.0,
            }

        frame_ms = (self.config.audio.chunk_samples / self.config.audio.sample_rate) * 1000.0
        hangover_limit = self.config.interruption.speech_hangover_frames
        min_speech_ms = self.config.interruption.min_speech_ms
        events: list[dict] = []

        async with self._state_lock:
            if self._closed:
                return frames[-1].to_dict()

            for frame in frames:
                if self.state == AgentState.SPEAKING:
                    if frame.is_speech:
                        if self._speech_frames == 0:
                            self._speech_onset_ts = time.perf_counter()
                        self._speech_frames += 1
                        self._non_speech_hangover = 0
                    elif self._speech_frames > 0:
                        self._non_speech_hangover += 1
                        if self._non_speech_hangover > hangover_limit:
                            self._speech_frames = 0
                            self._non_speech_hangover = 0
                            self._speech_onset_ts = None

                    if (self._speech_frames * frame_ms) >= min_speech_ms:
                        events.extend(self._enter_ducking_locked())

                elif self.state == AgentState.DUCKING:
                    self._duck_total_frames += 1
                    if frame.is_speech:
                        self._duck_speech_frames += 1
                        if not self._duck_in_speech:
                            self._duck_speech_bursts += 1
                            self._duck_in_speech = True
                    else:
                        self._duck_in_speech = False

        if events:
            await self._emit(events)

        return frames[-1].to_dict()

    async def process_interim_transcript(self, text: str) -> None:
        async with self._state_lock:
            if self._closed or self.state not in (AgentState.SPEAKING, AgentState.DUCKING):
                return
            turn_id = self._turn_id
            self._transcript_seq += 1
            seq = self._transcript_seq

        timeout_s = self.config.interruption.classifier_timeout_ms / 1000.0
        try:
            async with self._classifier_sem:
                result: ClassificationResult = await asyncio.wait_for(
                    asyncio.to_thread(self.classifier.evaluate, text),
                    timeout=timeout_s,
                )
        except asyncio.TimeoutError:
            logger.warning(
                "[%s] Classifier timed out after %.0fms for transcript=%r",
                self.session_id,
                self.config.interruption.classifier_timeout_ms,
                text,
            )
            result = ClassificationResult(
                decision=TranscriptDecision.UNCERTAIN,
                confidence=0.0,
                source="timeout",
                latency_ms=float(self.config.interruption.classifier_timeout_ms),
            )
        except Exception:
            logger.exception("[%s] Classifier evaluation failed", self.session_id)
            result = ClassificationResult(
                decision=TranscriptDecision.UNCERTAIN,
                confidence=0.0,
                source="error",
                latency_ms=0.0,
            )

        events: list[dict] = [
            {
                "type": "classifier",
                "transcript": text,
                "decision": result.decision.value,
                "confidence": round(result.confidence, 3),
                "source": result.source,
                "latency_ms": round(result.latency_ms, 2),
                "turn_id": turn_id,
                "stale": False,
            }
        ]

        async with self._state_lock:
            is_stale = (
                self._closed
                or self._turn_id != turn_id
                or seq != self._transcript_seq
                or self.state not in (AgentState.SPEAKING, AgentState.DUCKING)
            )
            if is_stale:
                events[0]["stale"] = True
            elif result.decision == TranscriptDecision.HARD_INTERRUPT:
                events.extend(
                    self._trigger_hard_interrupt_locked(
                        f"semantic_interrupt ({result.confidence:.2f}, {result.source})"
                    )
                )
            elif (
                result.decision == TranscriptDecision.IGNORE_BACKCHANNEL
                and self.state == AgentState.DUCKING
                and self.config.interruption.allow_backchannel_resume
            ):
                self._cancel_duck_timer_locked()
                self._reset_counters_locked()
                events.extend(
                    self._transition_locked(
                        AgentState.SPEAKING,
                        f"semantic_backchannel ({result.confidence:.2f}, {result.source})",
                    )
                )

        await self._emit(events)

    def _enter_ducking_locked(self) -> list[dict]:
        self._duck_total_frames = 0
        self._duck_speech_frames = 0
        self._duck_speech_bursts = 0
        self._duck_in_speech = False
        extra: dict = {}
        if self._speech_onset_ts is not None:
            extra["duck_latency_ms"] = round(
                (time.perf_counter() - self._speech_onset_ts) * 1000.0, 2
            )
        events = self._transition_locked(AgentState.DUCKING, "vad_and_snr_gate_met", extra)
        self._cancel_duck_timer_locked()
        turn_id = self._turn_id
        self._duck_task = asyncio.create_task(
            self._duck_watchdog(turn_id),
            name=f"duck-watchdog-{self.session_id}-{turn_id}",
        )
        return events

    async def _duck_watchdog(self, expected_turn_id: int) -> None:
        try:
            await asyncio.sleep(self.config.interruption.soft_duck_timeout_ms / 1000.0)
        except asyncio.CancelledError:
            return

        events: list[dict] = []
        async with self._state_lock:
            # Clear task reference first so _trigger_hard_interrupt_locked never cancels itself.
            if self._duck_task is asyncio.current_task():
                self._duck_task = None

            if (
                self._closed
                or self._turn_id != expected_turn_id
                or self.state != AgentState.DUCKING
            ):
                return

            ratio = (
                self._duck_speech_frames / self._duck_total_frames
                if self._duck_total_frames > 0
                else 0.0
            )

            sustained = ratio >= self.config.interruption.min_duck_speech_ratio
            stuttered = (
                self._duck_speech_bursts >= self.config.interruption.min_duck_speech_bursts
            )

            if not self.config.interruption.require_transcript_for_interrupt and (
                sustained or stuttered
            ):
                reason = (
                    f"sustained_speech_ratio={ratio:.2f}"
                    if sustained
                    else f"stutter_bursts={self._duck_speech_bursts} (ratio={ratio:.2f})"
                )
                events.extend(self._trigger_hard_interrupt_locked(reason))
            else:
                self._reset_counters_locked()
                events.extend(
                    self._transition_locked(
                        AgentState.SPEAKING,
                        f"resumed_low_speech_ratio={ratio:.2f}",
                    )
                )

        if events:
            await self._emit(events)

    def _trigger_hard_interrupt_locked(self, reason: str) -> list[dict]:
        barge_in_ms = (
            round((time.perf_counter() - self._speech_onset_ts) * 1000.0, 2)
            if self._speech_onset_ts is not None
            else None
        )
        self._turn_id += 1
        self._cancel_duck_timer_locked()
        self._reset_counters_locked()
        flush_event: dict = {
            "type": "flush_audio",
            "reason": reason,
            "turn_id": self._turn_id,
        }
        if barge_in_ms is not None:
            flush_event["barge_in_latency_ms"] = barge_in_ms

        events = [flush_event]
        events.extend(
            self._transition_locked(
                AgentState.LISTENING,
                reason,
                {"barge_in_latency_ms": barge_in_ms} if barge_in_ms is not None else None,
            )
        )
        return events

    def _reset_counters_locked(self) -> None:
        self._speech_frames = 0
        self._non_speech_hangover = 0
        self._speech_onset_ts = None
        self._duck_total_frames = 0
        self._duck_speech_frames = 0
        self._duck_speech_bursts = 0
        self._duck_in_speech = False

    def _cancel_duck_timer_locked(self) -> None:
        task = self._duck_task
        self._duck_task = None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
