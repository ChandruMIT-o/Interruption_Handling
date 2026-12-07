# Duplex Interruption Handling Service

A low-latency, config-driven Python service for handling **real-time human barge-in / interruptions** in full-duplex voice agent calls.

It runs **in parallel** with an active voice agent call to distinguish genuine user interruptions (e.g., *"wait hold on"*, sustained speech) from passive backchannels (e.g., *"okay"*, *"ha ha"*, *"uh-huh"*) and ambient noise/clicks.

## Architecture

- **Acoustic & Energy Gate ([core/vad.py](core/vad.py)):** Streaming `SileroVAD` with a clamped adaptive ambient noise floor, SNR margin check, NaN/Inf sanitization, and bounded buffer to guarantee low latency.
- **Parallel Reactive State Machine ([core/manager.py](core/manager.py)):** `IDLE` -> `SPEAKING` -> `DUCKING` -> `LISTENING` with:
  - `asyncio.Lock` serialization and `turn_id` / sequence tracking to eliminate TOCTOU and out-of-order interim transcript races.
  - Configurable speech hangover frames so brief consonant dips do not reset speech detection.
  - Non-blocking parallel transcript classification with timeouts and concurrency limits.
- **Hybrid Classifier ([core/classifier.py](core/classifier.py)):** Sub-millisecond config-driven fast-path (interrupt keywords, backchannel phrases, word-count heuristic) with optional cached zero-shot NLI (`transformers`) fallback.
- **Zero Hardcoded Parameters ([config.yaml](config.yaml) & [core/config.py](core/config.py)):** Every threshold, sample rate, chunk size, timeout, phrase list, and UI preset is defined in `config.yaml` and strictly validated via Pydantic v2.
- **WebSocket Server & Minimal Latency Tester ([server.py](server.py) & [static/index.html](static/index.html)):** FastAPI WebSocket service with a stripped-down browser tester for long agent speech, mic barge-in, and Spacebar-to-interrupt latency logging.

---

## Setup

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

**Core runtime (fast-path / hybrid without PyTorch):**
```powershell
pip install fastapi uvicorn[standard] websockets silero-vad-lite numpy pydantic pyyaml
```

**Full install (including zero-shot NLI model + pytest):**
```powershell
pip install -r requirements.txt
```

---

## Running the Service

Start the FastAPI + WebSocket server:

```powershell
.\.venv\Scripts\python.exe server.py
```

Or with auto-reload during development:

```powershell
.\.venv\Scripts\uvicorn.exe server:app --host 0.0.0.0 --port 8000 --reload
```

To use a custom configuration file:

```powershell
$env:INTERRUPTION_CONFIG_PATH = "path\to\custom_config.yaml"
.\.venv\Scripts\python.exe server.py
```

### Useful Endpoints

- **Testing Console UI:** `http://localhost:8000/`
- **Health Check:** `http://localhost:8000/health`
- **Active Config JSON:** `http://localhost:8000/api/config`
- **Duplex WebSocket:** `ws://localhost:8000/ws`

---

## Testing the Application

### 1. Unit & Concurrency Tests

Run with Python's built-in `unittest` (no extra packages needed):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Or with `pytest` (if installed):

```powershell
.\.venv\Scripts\pytest.exe -v
```

### 2. Acoustic & Semantic Benchmarks

```powershell
.\.venv\Scripts\python.exe benchmarks\run_benchmark.py
```

### 3. Interactive Browser Testing (`http://localhost:8000/`)

1. Click **Start Mic** to connect the WebSocket and start streaming mic audio.
2. Click **Agent Speak** to start a long continuous agent speech (configured in `config.yaml` under `ui.sample_agent_prompt`).
3. Press **`Space`** right before you start speaking to mark `T0`, then speak into the mic.
4. When the interruption triggers (`flush_audio`), the agent stops immediately and the log records the timestamp, trigger reason, and exact **Spacebar -> Interruption latency (ms)**.

---

## Configuration

All tuning knobs live in [config.yaml](config.yaml):

| Section | Key Parameters |
| :--- | :--- |
| `server` | `host`, `port`, `log_level`, `max_audio_chunk_bytes` |
| `audio` | `sample_rate`, `chunk_samples`, `max_buffer_chunks`, `valid_sample_rate_chunks` |
| `vad` | `probability_threshold`, `min_rms_db`, `snr_margin_db`, `noise_floor_alpha`, `initial_noise_floor_db`, `noise_floor_min_db`, `noise_floor_max_db` |
| `interruption` | `min_speech_ms`, `speech_hangover_frames`, `soft_duck_timeout_ms`, `min_duck_speech_ratio`, `classifier_timeout_ms`, `max_concurrent_classifications`, `allow_backchannel_resume` |
| `classifier` | `backend` (`fast_path` / `zero_shot` / `hybrid`), `fallback_on_missing_model`, `model_name`, `device`, `confidence_threshold`, `cache_size`, `fast_path` phrases & keywords |
| `ui` | `tts_rate`, `max_log_entries`, `sample_agent_prompt`, `test_transcripts` |
