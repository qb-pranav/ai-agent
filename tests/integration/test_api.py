from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.api.schemas import (
    ExecutionResult,
    GeneratedFileInfo,
    JobStatus,
    TokenUsage,
)
from app.config import Settings, get_settings
from app.main import create_app
from app.services.codex_adapter import CodexResponse
from app.services.orchestrator import JobOrchestrator


def test_codegen_payload_lifecycle_returns_script_and_selectors(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    app = create_app(test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings

    generated_script = (
        "const { test, expect } = require('@playwright/test');\n"
        "test('PIM redirect', async ({ page }) => {\n"
        "  await page.goto('https://opensource-demo.orangehrmlive.com/');\n"
        "  await page.getByRole('button', { name: 'Login' }).click();\n"
        "});\n"
    )

    workspace_manager = MagicMock()
    workspace_manager.prepare_workspace.return_value = tmp_path / "ws"
    workspace_manager.snapshot_files.return_value = {}
    workspace_manager.collect_generated_files.return_value = [
        GeneratedFileInfo(
            path="tests/orangehrm.spec.js",
            change_type="created",
            content=generated_script,
        )
    ]

    codex_adapter = MagicMock()
    codex_adapter.run_codex.return_value = CodexResponse(
        action_taken="generated",
        matched_scripts=["tests/orangehrm.spec.js"],
        test_command="npx playwright test tests/orangehrm.spec.js",
        summary="Generated OrangeHRM PIM redirect test",
        token_usage=TokenUsage(input_tokens=500, output_tokens=200, total_tokens=700),
        raw_events_count=3,
    )
    validator = MagicMock()
    validator.extract_selectors_map.return_value = {
        "line_4": "getByRole('button', { name: 'Login' })"
    }
    validator.run_tests.return_value = ExecutionResult(
        passed=True,
        exit_code=0,
        command="npx playwright test tests/orangehrm.spec.js",
        total_tests=1,
        passed_tests=1,
    )
    app.state.worker.orchestrator = JobOrchestrator(
        settings=test_settings,
        repository=app.state.repository,
        workspace_manager=workspace_manager,
        codex_adapter=codex_adapter,
        script_validator=validator,
    )

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model"] == "gpt-6-luna"

        payload = {
            "file_type_to_generate": "JS",
            "json_data": {
                "objective": "Verify redirection to Dashboard after going to PIM module",
                "web_url": "https://opensource-demo.orangehrmlive.com/",
                "guidance": [
                    {
                        "step_number": 0,
                        "step": "Navigate to the OrangeHRM login page.",
                        "expected_result": "The OrangeHRM login form should be displayed.",
                    }
                ],
                "output_format": "{'is_downloaded':''}",
                "params": {},
            },
            "org_id": "demo-org",
        }
        accepted = client.post("/api/v1/jobs", json=payload)
        assert accepted.status_code == 202
        accepted_body = accepted.json()
        job_id = accepted_body["job_id"]
        assert accepted_body["document_key"] == job_id
        assert accepted_body["status"] == JobStatus.QUEUED.value

        processed = app.state.worker.process_one()
        assert processed is True

        polled = client.get(f"/api/v1/jobs/{job_id}")
        assert polled.status_code == 200
        body = polled.json()
        assert body["status"] == JobStatus.COMPLETED.value
        assert body["message"] == "Completed"
        assert body["document_key"] == job_id
        assert body["data"] == generated_script
        assert body["code"] == generated_script
        assert body["selectors"] == {"line_4": "getByRole('button', { name: 'Login' })"}
        assert body["generated_files"][0]["content"] == generated_script
        assert body["token_usage"]["total_tokens"] == 700


def test_submit_job_rejects_incomplete_payload_and_unknown_job_404(
    test_settings: Settings,
) -> None:
    app = create_app(test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings

    with TestClient(app) as client:
        bad_payload = {"file_type_to_generate": "JS"}
        resp = client.post("/api/v1/jobs", json=bad_payload)
        assert resp.status_code == 422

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
            "target_environment": "https://www.saucedemo.com",
            "test_requirements": ["Test login"],
            "scripting_instructions": "Standalone JS test",
        }
        accepted = client.post("/api/v1/jobs", json=payload)
        assert accepted.status_code == 202
        job_id = accepted.json()["job_id"]

        polled = client.get(f"/api/v1/jobs/{job_id}")
        assert polled.status_code == 200
        assert polled.json()["model"] == "gemini-2.5-flash"
        assert polled.json()["message"] == "Processing"
