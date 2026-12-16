from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.api.schemas import (
    ExecutionResult,
    GeneratedFileInfo,
    GitResult,
    JobStatus,
    TokenUsage,
)
from app.config import Settings, get_settings
from app.main import create_app
from app.services.codex_adapter import CodexResponse
from app.services.orchestrator import JobOrchestrator


def test_health_and_job_lifecycle_api(test_settings: Settings, tmp_path: Path) -> None:
    app = create_app(test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings

    # Replace worker's orchestrator dependencies with deterministic mocks
    git_manager = MagicMock()
    git_manager.prepare_workspace.return_value = tmp_path / "repo"
    git_manager.get_changed_files.return_value = [
        GeneratedFileInfo(path="tests/cart.spec.ts", change_type="created")
    ]
    git_manager.commit_and_push.return_value = GitResult(
        commit_id="cafe1234", push_status="pushed", branch="qa/cart-removal"
    )
    codex_adapter = MagicMock()
    codex_adapter.run_codex.return_value = CodexResponse(
        action_taken="generated",
        matched_scripts=["tests/cart.spec.ts"],
        test_command="npx playwright test tests/cart.spec.ts",
        summary="Generated cart removal test",
        token_usage=TokenUsage(input_tokens=500, output_tokens=200, total_tokens=700),
        raw_events_count=3,
    )
    validator = MagicMock()
    validator.run_tests.return_value = ExecutionResult(
        passed=True,
        exit_code=0,
        command="npx playwright test tests/cart.spec.ts",
        total_tests=1,
        passed_tests=1,
    )
    app.state.worker.orchestrator = JobOrchestrator(
        settings=test_settings,
        repository=app.state.repository,
        git_manager=git_manager,
        codex_adapter=codex_adapter,
        script_validator=validator,
    )

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model"] == "gpt-6-luna"

        payload = {
            "repo_url": "https://github.com/org/sample-automation.git",
            "branch": "qa/cart-removal",
            "target_environment": "https://www.saucedemo.com",
            "test_requirements": ["Remove item from cart and verify badge disappears"],
            "scripting_instructions": "Use CartPage and InventoryPage",
        }
        accepted = client.post("/api/v1/jobs", json=payload)
        assert accepted.status_code == 202
        job_id = accepted.json()["job_id"]
        assert accepted.json()["status"] == JobStatus.QUEUED.value

        # Trigger one worker cycle deterministically
        processed = app.state.worker.process_one()
        assert processed is True

        polled = client.get(f"/api/v1/jobs/{job_id}")
        assert polled.status_code == 200
        body = polled.json()
        assert body["status"] == JobStatus.COMPLETED.value
        assert body["action_taken"] == "generated"
        assert body["git_result"]["commit_id"] == "cafe1234"
        assert body["token_usage"]["total_tokens"] == 700


def test_submit_job_rejects_disallowed_repo_and_unknown_job_404(
    test_settings: Settings,
) -> None:
    app = create_app(test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings

    with TestClient(app) as client:
        bad_payload = {
            "repo_url": "https://github.com/untrusted/repo.git",
            "branch": "qa/test",
            "target_environment": "staging",
            "test_requirements": ["Test login"],
            "scripting_instructions": "Follow POM",
        }
        resp = client.post("/api/v1/jobs", json=bad_payload)
        assert resp.status_code == 400

        not_found = client.get("/api/v1/jobs/nonexistent-id")
        assert not_found.status_code == 404


def test_health_and_job_use_gemini_model_when_provider_is_gemini(
    test_settings: Settings,
) -> None:
    gemini_settings = test_settings.model_copy(
        update={"agent_provider": "gemini", "gemini_model": "gemini-2.5-flash"}
    )
    app = create_app(gemini_settings)
    app.dependency_overrides[get_settings] = lambda: gemini_settings

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model"] == "gemini-2.5-flash"

        payload = {
            "repo_url": "https://github.com/org/sample-automation.git",
            "branch": "qa/gemini-check",
            "target_environment": "https://www.saucedemo.com",
            "test_requirements": ["Test login"],
            "scripting_instructions": "Follow POM",
        }
        accepted = client.post("/api/v1/jobs", json=payload)
        assert accepted.status_code == 202
        job_id = accepted.json()["job_id"]

        polled = client.get(f"/api/v1/jobs/{job_id}")
        assert polled.status_code == 200
        assert polled.json()["model"] == "gemini-2.5-flash"

