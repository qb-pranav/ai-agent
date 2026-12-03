import pytest
from pathlib import Path

from app.api.schemas import JobCreateRequest, TestRequirement
from app.config import Settings
from app.db.repository import JobRepository


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        database_path=tmp_path / "jobs.db",
        workspace_root=tmp_path / "workspaces",
        cleanup_workspace=True,
        codex_model="gpt-6-luna",
        max_retries=2,
        allowed_repos="https://github.com/org/",
        authorized_branch_prefixes="qa/,feature/",
        enable_in_process_worker=False,
    )


@pytest.fixture
def repository(test_settings: Settings) -> JobRepository:
    return JobRepository(test_settings.database_path)


@pytest.fixture
def sample_job_request() -> JobCreateRequest:
    return JobCreateRequest(
        repo_url="https://github.com/org/sample-automation.git",
        branch="qa/checkout-tests",
        target_environment="https://www.saucedemo.com",
        test_requirements=[
            TestRequirement(
                id="REQ-1",
                title="Empty credential validation",
                description="Verify error message when submitting empty login form",
                expected_result="Epic sadface: Username is required",
            )
        ],
        scripting_instructions="Follow existing Page Object Model conventions in src/pages.",
        framework="playwright",
    )

