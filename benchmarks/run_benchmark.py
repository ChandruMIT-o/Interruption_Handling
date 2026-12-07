import asyncio
import statistics
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import (
    AgentState,
    BaseInterruptionClassifier,
    InterruptionManager,
    ServiceConfig,
    TranscriptDecision,
    create_classifier,
)

# 40-case semantic dataset (expandable via JSON/CSV)
SEMANTIC_BENCHMARK_CASES = [
    # --- Backchannels (Expected: IGNORE_BACKCHANNEL) ---
    ("okay", False), ("yeah", False), ("uh-huh", False), ("mm-hmm", False),
    ("got it", False), ("makes sense", False), ("right", False), ("sure", False),
    ("haha", False), ("ha ha that's funny", False), ("interesting", False),
    ("understood", False), ("fair enough", False), ("cool", False),
    ("alright", False), ("yep", False), ("oh nice", False), ("mhm", False),
    ("I see", False), ("gotcha", False),

    # --- Real Interruptions (Expected: HARD_INTERRUPT) ---
    ("wait a second", True), ("hold on stop", True), ("actually that's wrong", True),
    ("can you repeat that", True), ("excuse me I have a question", True),
    ("no not that one", True), ("hang on let me check", True),
    ("sorry to interrupt but what was the price", True),
    ("pause for a moment", True), ("I already tried that", True),
    ("wait why did it charge me twice", True), ("change it to Tuesday instead", True),
    ("that's not my address", True), ("can we skip this part", True),
    ("hey I didn't catch the last number", True), ("stop talking", True),
    ("let me explain what happened", True), ("no I meant the other account", True),
    ("actually can you send that to my email", True), ("hold up", True),
]


def generate_audio(duration_s: float, sr: int, kind: str, amplitude: float) -> bytes:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    if kind == "silence":
        sig = np.zeros_like(t)
    elif kind == "noise":
        sig = np.random.normal(0, amplitude, size=t.shape).astype(np.float32)
    elif kind == "impulse":
        sig = np.zeros_like(t)
        sig[int(0.2 * sr):int(0.24 * sr)] = amplitude  # 40ms clap/click
    elif kind == "tone":
        sig = (amplitude * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    else:
        raise ValueError(kind)
    return sig.tobytes()


async def run_acoustic_benchmark(cfg: ServiceConfig, clf: BaseInterruptionClassifier) -> None:
    print("\n=== 1. ACOUSTIC / VAD GATE BENCHMARK ===")
    scenarios = [
        ("Pure Silence", "silence", 0.0, False),
        ("Ambient Noise (-42 dB)", "noise", 0.008, False),
        ("Loud Keyboard Click (40ms)", "impulse", 0.4, False),
        ("Faint Echo Bleed (-45 dB)", "tone", 0.005, False),
    ]

    for name, kind, amp, expect_interrupt in scenarios:
        events = []

        async def cb(e):
            events.append(e)

        mgr = InterruptionManager(cfg, clf, cb)
        await mgr.start_agent_speaking()

        # Warm up noise floor with 0.5s ambient
        await mgr.process_audio(generate_audio(0.5, cfg.audio.sample_rate, "noise", 0.005))
        # Feed 1.2s test signal
        await mgr.process_audio(generate_audio(1.2, cfg.audio.sample_rate, kind, amp))
        await asyncio.sleep((cfg.interruption.soft_duck_timeout_ms + 150) / 1000.0)

        interrupted = mgr.state == AgentState.LISTENING
        await mgr.close()
        status = "PASS" if interrupted == expect_interrupt else "FAIL"
        print(f"[{status}] {name:<30} | Interrupted={interrupted} (Expected={expect_interrupt})")


def run_semantic_benchmark(clf: BaseInterruptionClassifier) -> None:
    print(f"\n=== 2. SEMANTIC CLASSIFIER BENCHMARK (40 Cases | backend={clf.backend_name}) ===")
    tp = tn = fp = fn = uncertain = 0
    latencies_ms = []

    for text, expect_interrupt in SEMANTIC_BENCHMARK_CASES:
        t0 = time.perf_counter()
        res = clf.evaluate(text)
        decision, score = res.decision, res.confidence
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if decision == TranscriptDecision.UNCERTAIN:
            uncertain += 1
            pred = False
        else:
            pred = decision == TranscriptDecision.HARD_INTERRUPT

        if pred and expect_interrupt:
            tp += 1
        elif not pred and not expect_interrupt:
            tn += 1
        elif pred and not expect_interrupt:
            fp += 1
            print(f"  [FALSE INTERRUPT] '{text}' (score={score:.2f})")
        else:
            fn += 1
            print(f"  [MISSED INTERRUPT] '{text}' (score={score:.2f})")

    total = len(SEMANTIC_BENCHMARK_CASES)
    accuracy = (tp + tn) / total * 100
    fir = fp / max(1, (fp + tn)) * 100   # False Interruption Rate
    mir = fn / max(1, (fn + tp)) * 100   # Missed Interruption Rate
    p50 = statistics.median(latencies_ms)
    p95 = sorted(latencies_ms)[int(0.95 * len(latencies_ms))]

    print("\n--- Benchmark Summary ---")
    print(f"Accuracy:                 {accuracy:.1f}% ({tp + tn}/{total})")
    print(f"False Interruption Rate:  {fir:.1f}% (Backchannels wrongly stopping agent)")
    print(f"Missed Interruption Rate: {mir:.1f}% (Real barge-ins ignored)")
    print(f"Uncertain Fallback:       {uncertain}/{total}")
    print(f"Latency (CPU):            p50={p50:.1f}ms | p95={p95:.1f}ms")


async def main() -> None:
    cfg = ServiceConfig.from_yaml("config.yaml")
    print(f"Initializing classifier (configured backend={cfg.classifier.backend}) ...")
    clf = create_classifier(cfg.classifier)
    clf.warmup()
    print(f"Active classifier backend: {clf.backend_name}")

    await run_acoustic_benchmark(cfg, clf)
    run_semantic_benchmark(clf)


if __name__ == "__main__":
    asyncio.run(main())