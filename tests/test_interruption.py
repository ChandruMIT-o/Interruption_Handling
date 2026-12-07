import asyncio
import time
import unittest
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError

from core import (
    AdaptiveStreamingVAD,
    AgentState,
    BaseInterruptionClassifier,
    ClassificationResult,
    FastPathClassifier,
    InterruptionManager,
    ServiceConfig,
    TranscriptDecision,
    VADFrame,
    create_classifier,
)


def make_fast_config() -> ServiceConfig:
    cfg = ServiceConfig.from_yaml("config.yaml")
    # Keep tests fast while still using config-driven parameters
    cfg.interruption.min_speech_ms = 64
    cfg.interruption.soft_duck_timeout_ms = 120
    cfg.interruption.speech_hangover_frames = 2
    cfg.classifier.backend = "fast_path"
    return cfg


class DelayedClassifier(BaseInterruptionClassifier):
    def __init__(self, delay_s: float, decision: TranscriptDecision, confidence: float = 0.95):
        self.delay_s = delay_s
        self.decision = decision
        self.confidence = confidence

    @property
    def backend_name(self) -> str:
        return "delayed_test"

    def evaluate(self, transcript: str) -> ClassificationResult:
        time.sleep(self.delay_s)
        return ClassificationResult(
            decision=self.decision,
            confidence=self.confidence,
            source=f"delayed:{transcript}",
            latency_ms=self.delay_s * 1000.0,
        )


class TestConfigValidation(unittest.TestCase):
    def test_load_default_yaml(self) -> None:
        cfg = ServiceConfig.from_yaml("config.yaml")
        self.assertEqual(cfg.audio.sample_rate, 16000)
        self.assertEqual(cfg.audio.chunk_samples, 512)

    def test_invalid_chunk_size_rejected(self) -> None:
        cfg_data = ServiceConfig.from_yaml("config.yaml").model_dump()
        cfg_data["audio"]["chunk_samples"] = 0
        with self.assertRaises(ValidationError):
            ServiceConfig.model_validate(cfg_data)

    def test_mismatched_sample_rate_and_chunk_rejected(self) -> None:
        cfg_data = ServiceConfig.from_yaml("config.yaml").model_dump()
        cfg_data["audio"]["chunk_samples"] = 256  # invalid for 16000 Hz
        with self.assertRaises(ValidationError):
            ServiceConfig.model_validate(cfg_data)

    def test_invalid_noise_floor_bounds_rejected(self) -> None:
        cfg_data = ServiceConfig.from_yaml("config.yaml").model_dump()
        cfg_data["vad"]["noise_floor_min_db"] = -20.0
        cfg_data["vad"]["noise_floor_max_db"] = -50.0
        with self.assertRaises(ValidationError):
            ServiceConfig.model_validate(cfg_data)


class TestAdaptiveStreamingVAD(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = make_fast_config()
        self.vad = AdaptiveStreamingVAD(self.cfg.audio, self.cfg.vad)

    def test_unaligned_bytes_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.vad.process_pcm_bytes(b"\x00\x01\x02")

    def test_nan_samples_sanitized(self) -> None:
        bad = np.full(self.cfg.audio.chunk_samples, np.nan, dtype=np.float32).tobytes()
        frames = self.vad.process_pcm_bytes(bad)
        self.assertEqual(len(frames), 1)
        self.assertFalse(frames[0].is_speech)

    def test_noise_floor_clamped_on_silence(self) -> None:
        silence = np.zeros(self.cfg.audio.chunk_samples * 50, dtype=np.float32).tobytes()
        self.vad.process_pcm_bytes(silence)
        self.assertGreaterEqual(self.vad.noise_floor_db, self.cfg.vad.noise_floor_min_db)
        self.assertLessEqual(self.vad.noise_floor_db, self.cfg.vad.noise_floor_max_db)

    def test_high_confidence_mild_voice_passes_vad_gate(self) -> None:
        # ~ -51 dBFS signal (softer than standard min_rms_db=-48, above mild_voice_min_rms_db=-55)
        self.vad.noise_floor_db = -58.0
        mild_chunk = np.full(self.cfg.audio.chunk_samples, 0.0028, dtype=np.float32).tobytes()
        with patch.object(self.vad._vad, "process", return_value=0.85):
            frames = self.vad.process_pcm_bytes(mild_chunk)
        self.assertEqual(len(frames), 1)
        self.assertTrue(frames[0].is_speech)


class TestClassifier(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = make_fast_config()
        self.clf = create_classifier(self.cfg.classifier)

    def test_backchannel_detected(self) -> None:
        res = self.clf.evaluate("Okay!")
        self.assertEqual(res.decision, TranscriptDecision.IGNORE_BACKCHANNEL)

    def test_interrupt_keyword_beats_backchannel(self) -> None:
        res = self.clf.evaluate("yeah, wait a second")
        self.assertEqual(res.decision, TranscriptDecision.HARD_INTERRUPT)

    def test_word_count_triggers_interrupt(self) -> None:
        res = self.clf.evaluate("can we check my billing date")
        self.assertEqual(res.decision, TranscriptDecision.HARD_INTERRUPT)


class TestInterruptionManager(unittest.IsolatedAsyncioTestCase):
    async def test_watchdog_sustained_speech_triggers_listening_without_self_cancel(self) -> None:
        cfg = make_fast_config()
        clf = FastPathClassifier(cfg.classifier)
        events: list[dict] = []

        async def cb(e: dict) -> None:
            events.append(e)

        mgr = InterruptionManager(cfg, clf, cb, session_id="test-watchdog")
        await mgr.start_agent_speaking()

        speech_frame = VADFrame(
            is_speech=True,
            prob=0.92,
            rms_db=-22.0,
            snr_db=30.0,
            noise_floor_db=-52.0,
            latency_ms=0.2,
        )

        with patch.object(mgr.vad, "process_pcm_bytes", return_value=[speech_frame, speech_frame]):
            await mgr.process_audio(b"\x00" * 16)
            self.assertEqual(mgr.state, AgentState.DUCKING)
            # Sustained speech during ducking
            await mgr.process_audio(b"\x00" * 16)

        await asyncio.sleep((cfg.interruption.soft_duck_timeout_ms + 80) / 1000.0)

        self.assertEqual(mgr.state, AgentState.LISTENING)
        event_types = [e["type"] for e in events]
        self.assertIn("flush_audio", event_types)
        await mgr.close()

    async def test_watchdog_low_speech_ratio_resumes_speaking(self) -> None:
        cfg = make_fast_config()
        clf = FastPathClassifier(cfg.classifier)
        events: list[dict] = []

        async def cb(e: dict) -> None:
            events.append(e)

        mgr = InterruptionManager(cfg, clf, cb, session_id="test-resume")
        await mgr.start_agent_speaking()

        speech_frame = VADFrame(True, 0.9, -20.0, 30.0, -50.0, 0.2)
        silent_frame = VADFrame(False, 0.05, -60.0, 0.0, -60.0, 0.2)

        with patch.object(mgr.vad, "process_pcm_bytes", return_value=[speech_frame, speech_frame]):
            await mgr.process_audio(b"\x00" * 16)
        self.assertEqual(mgr.state, AgentState.DUCKING)

        with patch.object(mgr.vad, "process_pcm_bytes", return_value=[silent_frame, silent_frame]):
            await mgr.process_audio(b"\x00" * 16)

        await asyncio.sleep((cfg.interruption.soft_duck_timeout_ms + 80) / 1000.0)
        self.assertEqual(mgr.state, AgentState.SPEAKING)
        await mgr.close()

    async def test_hangover_tolerates_brief_vad_dip(self) -> None:
        cfg = make_fast_config()
        clf = FastPathClassifier(cfg.classifier)
        mgr = InterruptionManager(cfg, clf, lambda e: asyncio.sleep(0), session_id="test-hangover")
        await mgr.start_agent_speaking()

        speech = VADFrame(True, 0.9, -20.0, 30.0, -50.0, 0.2)
        dip = VADFrame(False, 0.2, -55.0, 0.0, -55.0, 0.2)

        # 1 speech frame + 1 dip (within hangover=2) + 1 speech frame => reaches 64ms -> DUCKING
        with patch.object(mgr.vad, "process_pcm_bytes", return_value=[speech, dip, speech]):
            await mgr.process_audio(b"\x00" * 16)

        self.assertEqual(mgr.state, AgentState.DUCKING)
        await mgr.close()

    async def test_stale_transcript_after_agent_stops_does_not_interrupt(self) -> None:
        cfg = make_fast_config()
        clf = DelayedClassifier(delay_s=0.08, decision=TranscriptDecision.HARD_INTERRUPT)
        events: list[dict] = []

        async def cb(e: dict) -> None:
            events.append(e)

        mgr = InterruptionManager(cfg, clf, cb, session_id="test-stale")
        await mgr.start_agent_speaking()

        task = asyncio.create_task(mgr.process_interim_transcript("wait hold on"))
        await asyncio.sleep(0.02)
        await mgr.stop_agent_speaking()
        await task

        self.assertEqual(mgr.state, AgentState.IDLE)
        self.assertNotIn("flush_audio", [e["type"] for e in events])
        clf_events = [e for e in events if e["type"] == "classifier"]
        self.assertEqual(len(clf_events), 1)
        self.assertTrue(clf_events[0]["stale"])
        await mgr.close()

    async def test_backchannel_during_ducking_resumes_speaking(self) -> None:
        cfg = make_fast_config()
        clf = FastPathClassifier(cfg.classifier)
        mgr = InterruptionManager(cfg, clf, lambda e: asyncio.sleep(0), session_id="test-bc")
        await mgr.start_agent_speaking()

        speech = VADFrame(True, 0.9, -20.0, 30.0, -50.0, 0.2)
        with patch.object(mgr.vad, "process_pcm_bytes", return_value=[speech, speech]):
            await mgr.process_audio(b"\x00" * 16)
        self.assertEqual(mgr.state, AgentState.DUCKING)

        await mgr.process_interim_transcript("okay")
        self.assertEqual(mgr.state, AgentState.SPEAKING)
        await mgr.close()

    async def test_stuttering_bursts_during_ducking_trigger_interrupt(self) -> None:
        cfg = make_fast_config()
        clf = FastPathClassifier(cfg.classifier)
        events: list[dict] = []

        async def cb(e: dict) -> None:
            events.append(e)

        mgr = InterruptionManager(cfg, clf, cb, session_id="test-stutter")
        await mgr.start_agent_speaking()

        speech = VADFrame(True, 0.85, -45.0, 10.0, -55.0, 0.2)
        pause = VADFrame(False, 0.10, -58.0, 0.0, -58.0, 0.2)

        with patch.object(mgr.vad, "process_pcm_bytes", return_value=[speech, speech]):
            await mgr.process_audio(b"\x00" * 16)
        self.assertEqual(mgr.state, AgentState.DUCKING)

        # Low ratio (2/10 = 0.20 < 0.35), but 2 distinct stutter bursts separated by pauses
        stutter_seq = [speech, pause, pause, pause, pause, speech, pause, pause, pause, pause]
        with patch.object(mgr.vad, "process_pcm_bytes", return_value=stutter_seq):
            await mgr.process_audio(b"\x00" * 16)

        await asyncio.sleep((cfg.interruption.soft_duck_timeout_ms + 80) / 1000.0)
        self.assertEqual(mgr.state, AgentState.LISTENING)
        flush = [e for e in events if e["type"] == "flush_audio"]
        self.assertEqual(len(flush), 1)
        self.assertIn("stutter_bursts=2", flush[0]["reason"])
        await mgr.close()


if __name__ == "__main__":
    unittest.main()
