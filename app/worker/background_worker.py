import logging
import threading
from typing import Optional

from app.config import Settings
from app.db.repository import JobRepository
from app.services.orchestrator import JobOrchestrator

logger = logging.getLogger(__name__)


class BackgroundWorker:
    """Separate background worker thread that polls SQLite for queued jobs."""

    def __init__(
        self,
        settings: Settings,
        repository: JobRepository,
        orchestrator: Optional[JobOrchestrator] = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.orchestrator = orchestrator or JobOrchestrator(settings, repository)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="scripting-agent-worker",
            daemon=True,
        )
        self._thread.start()
        logger.info("Background worker started")

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        logger.info("Background worker stopped")

    def process_one(self) -> bool:
        claimed = self.repository.claim_next_queued_job()
        if not claimed:
            return False
        job_id, payload = claimed
        logger.info("Worker picked up job %s", job_id)
        self.orchestrator.execute_job(job_id, payload)
        return True

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                processed = self.process_one()
                if not processed:
                    self._stop_event.wait(self.settings.worker_poll_interval_seconds)
            except Exception:
                logger.exception("Unhandled error in background worker loop")
                self._stop_event.wait(self.settings.worker_poll_interval_seconds)

