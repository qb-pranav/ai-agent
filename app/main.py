import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI

from app.api.routes import router
from app.config import Settings, get_settings
from app.db.repository import JobRepository
from app.worker.background_worker import BackgroundWorker


def create_app(custom_settings: Optional[Settings] = None) -> FastAPI:
    settings = custom_settings or get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    repository = JobRepository(settings.database_path)
    worker = BackgroundWorker(settings=settings, repository=repository)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        app_instance.state.settings = settings
        app_instance.state.repository = repository
        app_instance.state.worker = worker
        if settings.enable_in_process_worker:
            worker.start()
        try:
            yield
        finally:
            if settings.enable_in_process_worker:
                worker.stop()
            worker.orchestrator.langfuse_tracker.shutdown()

    app = FastAPI(
        title="AI Scripting Agent",
        version="1.0.0",
        description="Independent AI-powered test scripting service using FastAPI, SQLite, and Codex CLI.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.repository = repository
    app.state.worker = worker
    app.include_router(router)
    return app


app = create_app()

