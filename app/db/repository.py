import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from app.api.schemas import (
    ExecutionResult,
    GeneratedFileInfo,
    JobCreateRequest,
    JobStatus,
    JobStatusResponse,
    TokenUsage,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    return datetime.fromisoformat(value)


def _status_message(status: JobStatus) -> str:
    if status == JobStatus.COMPLETED:
        return "Completed"
    if status == JobStatus.FAILED:
        return "Error"
    return "Processing"


class JobRepository:
    """Thread-safe SQLite repository for scripting job persistence."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    model TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    action_taken TEXT,
                    matched_scripts_json TEXT,
                    generated_files_json TEXT,
                    generated_code TEXT,
                    selectors_json TEXT,
                    execution_result_json TEXT,
                    git_result_json TEXT,
                    token_usage_json TEXT,
                    retries_used INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT
                );
                """
            )
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(jobs);").fetchall()
            }
            if "generated_code" not in existing_cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN generated_code TEXT;")
            if "selectors_json" not in existing_cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN selectors_json TEXT;")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_status_created ON jobs(status, created_at);"
            )

    def health_check(self) -> bool:
        try:
            with self._connect() as conn:
                conn.execute("SELECT 1;").fetchone()
            return True
        except sqlite3.Error:
            return False

    def create_job(self, job_id: str, model: str, payload: JobCreateRequest) -> JobStatusResponse:
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, status, model, payload_json, retries_used, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 0, ?, ?);
                """,
                (job_id, JobStatus.QUEUED.value, model, payload.model_dump_json(), now, now),
            )
        job = self.get_job(job_id)
        assert job is not None
        return job

    def get_job(self, job_id: str) -> Optional[JobStatusResponse]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?;", (job_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_response(row)

    def get_job_payload(self, job_id: str) -> Optional[JobCreateRequest]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM jobs WHERE job_id = ?;", (job_id,)
            ).fetchone()
        if row is None:
            return None
        return JobCreateRequest.model_validate_json(row["payload_json"])

    def claim_next_queued_job(self) -> Optional[tuple[str, JobCreateRequest]]:
        """Atomically claim the oldest queued job and transition it to running."""
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT job_id, payload_json
                FROM jobs
                WHERE status = ?
                ORDER BY created_at ASC
                LIMIT 1;
                """,
                (JobStatus.QUEUED.value,),
            ).fetchone()
            if row is None:
                return None

            cursor = conn.execute(
                """
                UPDATE jobs
                SET status = ?, started_at = ?, updated_at = ?
                WHERE job_id = ? AND status = ?;
                """,
                (
                    JobStatus.RUNNING.value,
                    now,
                    now,
                    row["job_id"],
                    JobStatus.QUEUED.value,
                ),
            )
            if cursor.rowcount == 0:
                return None

            payload = JobCreateRequest.model_validate_json(row["payload_json"])
            return row["job_id"], payload

    def complete_job(
        self,
        job_id: str,
        *,
        status: JobStatus,
        action_taken: Optional[str] = None,
        matched_scripts: Optional[list[str]] = None,
        generated_files: Optional[list[GeneratedFileInfo]] = None,
        generated_code: Optional[str] = None,
        selectors: Optional[Dict[str, Any]] = None,
        execution_result: Optional[ExecutionResult] = None,
        token_usage: Optional[TokenUsage] = None,
        retries_used: int = 0,
        error: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = _utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    action_taken = ?,
                    matched_scripts_json = ?,
                    generated_files_json = ?,
                    generated_code = ?,
                    selectors_json = ?,
                    execution_result_json = ?,
                    token_usage_json = ?,
                    retries_used = ?,
                    error = ?,
                    metadata_json = ?,
                    updated_at = ?,
                    completed_at = ?
                WHERE job_id = ?;
                """,
                (
                    status.value,
                    action_taken,
                    json.dumps(matched_scripts or []),
                    json.dumps([item.model_dump() for item in (generated_files or [])]),
                    generated_code,
                    json.dumps(selectors or {}),
                    execution_result.model_dump_json() if execution_result else None,
                    token_usage.model_dump_json() if token_usage else None,
                    retries_used,
                    error,
                    json.dumps(metadata or {}),
                    now,
                    now,
                    job_id,
                ),
            )

    def _row_to_response(self, row: sqlite3.Row) -> JobStatusResponse:
        status = JobStatus(row["status"])
        matched_scripts = (
            json.loads(row["matched_scripts_json"]) if row["matched_scripts_json"] else []
        )
        generated_files = (
            [GeneratedFileInfo.model_validate(item) for item in json.loads(row["generated_files_json"])]
            if row["generated_files_json"]
            else []
        )
        selectors = json.loads(row["selectors_json"]) if row["selectors_json"] else {}
        execution_result = (
            ExecutionResult.model_validate_json(row["execution_result_json"])
            if row["execution_result_json"]
            else None
        )
        token_usage = (
            TokenUsage.model_validate_json(row["token_usage_json"])
            if row["token_usage_json"]
            else None
        )
        metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}

        generated_code = row["generated_code"]
        if generated_code is None and generated_files:
            generated_code = next(
                (item.content for item in generated_files if item.content),
                None,
            )

        return JobStatusResponse(
            job_id=row["job_id"],
            document_key=row["job_id"],
            status=status,
            message=_status_message(status),
            created_at=_parse_dt(row["created_at"]),  # type: ignore[arg-type]
            updated_at=_parse_dt(row["updated_at"]),  # type: ignore[arg-type]
            started_at=_parse_dt(row["started_at"]),
            completed_at=_parse_dt(row["completed_at"]),
            model=row["model"],
            action_taken=row["action_taken"],
            matched_scripts=matched_scripts,
            data=generated_code,
            code=generated_code,
            selectors=selectors,
            generated_files=generated_files,
            execution_result=execution_result,
            token_usage=token_usage,
            retries_used=row["retries_used"],
            error=row["error"],
            metadata=metadata,
        )
