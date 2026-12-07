import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import uuid

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

from core import InterruptionManager, ServiceConfig, create_classifier

CONFIG_ENV_VAR = "INTERRUPTION_CONFIG_PATH"
DEFAULT_CONFIG_PATH = "config.yaml"

logger = logging.getLogger("interruption_service")


def load_service_config() -> ServiceConfig:
    cfg_path = os.environ.get(CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH)
    return ServiceConfig.from_yaml(cfg_path)


def create_app(config: ServiceConfig | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg = config or load_service_config()
        logging.basicConfig(
            level=getattr(logging, cfg.server.log_level, logging.INFO),
            format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        )
        classifier = create_classifier(cfg.classifier)
        await asyncio.to_thread(classifier.warmup)

        app.state.config = cfg
        app.state.classifier = classifier
        app.state.active_sessions = set()
        logger.info(
            "Service ready | backend=%s | sr=%d | chunk=%d",
            classifier.backend_name,
            cfg.audio.sample_rate,
            cfg.audio.chunk_samples,
        )
        yield
        logger.info("Service shutting down.")

    app = FastAPI(title="Duplex Interruption Service", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        cfg: ServiceConfig = app.state.config
        index_path = Path(cfg.server.static_dir) / cfg.server.index_file
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "backend": app.state.classifier.backend_name,
                "active_sessions": len(app.state.active_sessions),
            }
        )

    @app.get("/api/config")
    async def get_config() -> JSONResponse:
        cfg: ServiceConfig = app.state.config
        return JSONResponse(
            {
                "audio": cfg.audio.model_dump(),
                "vad": cfg.vad.model_dump(),
                "interruption": cfg.interruption.model_dump(),
                "classifier": {
                    "backend": app.state.classifier.backend_name,
                    "configured_backend": cfg.classifier.backend,
                    "confidence_threshold": cfg.classifier.confidence_threshold,
                },
                "ui": cfg.ui.model_dump(),
            }
        )

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        cfg: ServiceConfig = app.state.config
        classifier = app.state.classifier
        session_id = uuid.uuid4().hex[:8]
        await ws.accept()
        app.state.active_sessions.add(session_id)

        send_lock = asyncio.Lock()
        pending_tasks: set[asyncio.Task] = set()

        async def send_event(payload: dict) -> None:
            async with send_lock:
                await ws.send_text(json.dumps(payload))

        manager = InterruptionManager(
            cfg,
            classifier=classifier,
            on_event=send_event,
            session_id=session_id,
        )
        await send_event(
            {
                "type": "state",
                "state": manager.state.value,
                "reason": "connected",
                "session_id": session_id,
                "backend": classifier.backend_name,
            }
        )

        try:
            while True:
                message = await ws.receive()
                if message.get("type") == "websocket.disconnect":
                    break

                raw_bytes = message.get("bytes")
                raw_text = message.get("text")

                if raw_bytes is not None:
                    if len(raw_bytes) > cfg.server.max_audio_chunk_bytes:
                        await send_event(
                            {
                                "type": "error",
                                "message": (
                                    f"Audio chunk ({len(raw_bytes)}B) exceeds limit "
                                    f"({cfg.server.max_audio_chunk_bytes}B)"
                                ),
                            }
                        )
                        continue
                    try:
                        vad_frame = await manager.process_audio(raw_bytes)
                    except ValueError as exc:
                        await send_event({"type": "error", "message": str(exc)})
                        continue
                    await send_event({"type": "vad", **vad_frame})

                elif raw_text is not None:
                    try:
                        data = json.loads(raw_text)
                    except json.JSONDecodeError:
                        await send_event({"type": "error", "message": "Invalid JSON payload"})
                        continue

                    action = data.get("action")
                    if action == "start_speaking":
                        await manager.start_agent_speaking()
                    elif action == "stop_speaking":
                        await manager.stop_agent_speaking()
                    elif action == "reset":
                        await manager.reset_to_idle("client_reset")
                    elif action == "ping":
                        await send_event({"type": "pong", "ts": data.get("ts")})
                    elif action == "transcript":
                        text = str(data.get("text", ""))
                        # Run classification concurrently so audio streaming is never blocked
                        task = asyncio.create_task(manager.process_interim_transcript(text))
                        pending_tasks.add(task)
                        task.add_done_callback(pending_tasks.discard)
                    else:
                        await send_event(
                            {"type": "error", "message": f"Unknown action: {action!r}"}
                        )

        except WebSocketDisconnect:
            logger.info("[%s] WebSocket disconnected", session_id)
        finally:
            for task in list(pending_tasks):
                task.cancel()
            await manager.close()
            app.state.active_sessions.discard(session_id)

    return app


app = create_app()


if __name__ == "__main__":
    cfg = load_service_config()
    uvicorn.run(
        "server:app",
        host=cfg.server.host,
        port=cfg.server.port,
        log_level=cfg.server.log_level.lower(),
    )
