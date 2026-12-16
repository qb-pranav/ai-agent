import uuid
from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.api.schemas import (
    HealthResponse,
    JobAcceptedResponse,
    JobCreateRequest,
    JobStatusResponse,
)
from app.config import Settings, get_settings
from app.db.repository import JobRepository
from app.services.git_manager import GitManager, GitValidationError

router = APIRouter()


def get_repository(request: Request) -> JobRepository:
    return request.app.state.repository


@router.get("/health", response_model=HealthResponse, tags=["health"])
def health_check(
    settings: Settings = Depends(get_settings),
    repository: JobRepository = Depends(get_repository),
) -> HealthResponse:
    db_ok = repository.health_check()
    if not db_ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="SQLite database is unavailable",
        )
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        database="ok",
        model=settings.active_model,
    )


@router.post(
    "/api/v1/jobs",
    response_model=JobAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["jobs"],
)
def submit_job(
    payload: JobCreateRequest,
    settings: Settings = Depends(get_settings),
    repository: JobRepository = Depends(get_repository),
) -> JobAcceptedResponse:
    git_manager = GitManager(settings)
    try:
        git_manager.validate_repository(payload.repo_url)
        git_manager.validate_branch(payload.branch)
    except GitValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    job_id = uuid.uuid4().hex
    created = repository.create_job(job_id=job_id, model=settings.active_model, payload=payload)
    return JobAcceptedResponse(
        job_id=created.job_id,
        status=created.status,
        created_at=created.created_at,
    )


@router.get(
    "/api/v1/jobs/{job_id}",
    response_model=JobStatusResponse,
    tags=["jobs"],
)
def get_job_status(
    job_id: str,
    repository: JobRepository = Depends(get_repository),
) -> JobStatusResponse:
    job = repository.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found",
        )
    return job

