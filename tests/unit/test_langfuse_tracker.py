import uuid
from contextlib import contextmanager
from typing import Any, List
from unittest.mock import MagicMock

from app.api.schemas import ExecutionResult, JobCreateRequest, TokenUsage
from app.config import Settings
from app.services.codex_adapter import CodexResponse
from app.services.langfuse_tracker import (
    LangfuseTracker,
    sanitize_request_input,
    to_langfuse_usage_details,
)


def test_to_langfuse_usage_details_splits_cached_into_exclusive_buckets() -> None:
    usage = TokenUsage(
        input_tokens=62239,
        cached_input_tokens=56247,
        output_tokens=893,
        total_tokens=63132,
    )
    details = to_langfuse_usage_details(usage)

    assert details == {
        "input": 5992,
        "input_cached_tokens": 56247,
        "output": 893,
        "total": 63132,
    }


def test_sanitize_request_input_masks_credentials_and_tokens() -> None:
    req = JobCreateRequest(
        file_type_to_generate="JS",
        json_data={
            "objective": "Login with Admin and super-secret-pw",
            "web_url": "https://opensource-demo.orangehrmlive.com/",
            "guidance": [
                {
                    "step_number": 0,
                    "step": "Enter Admin and super-secret-pw",
                    "expected_result": "Logged in",
                }
            ],
            "is_login_needed": True,
            "user_name": "Admin",
            "password": "super-secret-pw",
            "params": {"api_token": "tok-999", "env": "staging"},
        },
        genai_params={"ai_token": "enc-tok-123"},
    )
    sanitized = sanitize_request_input(
        req,
        ["super-secret-pw", "tok-999", "enc-tok-123"],
    )

    assert "super-secret-pw" not in str(sanitized)
    assert "tok-999" not in str(sanitized)
    assert sanitized["params"]["api_token"] == "***"
    assert sanitized["params"]["env"] == "staging"
    assert sanitized["steps"][0]["step"] == "Enter Admin and ***"


def test_langfuse_tracker_does_not_mask_ui_labels_matching_username(
    test_settings: Settings,
) -> None:
    req = JobCreateRequest(
        file_type_to_generate="JS",
        json_data={
            "objective": "Verify Admin sidebar navigation",
            "web_url": "https://opensource-demo.orangehrmlive.com/",
            "guidance": [
                {
                    "step_number": 0,
                    "step": "Click Admin in left sidebar",
                    "expected_result": "System Users heading is visible",
                }
            ],
            "is_login_needed": True,
            "user_name": "Admin",
            "password": "secret123",
        },
    )
    from app.services.langfuse_tracker import _extract_secrets

    secrets = _extract_secrets(req)
    assert secrets == ["secret123"]
    sanitized = sanitize_request_input(req, secrets)
    assert sanitized["steps"][0]["step"] == "Click Admin in left sidebar"


def test_langfuse_tracker_noop_when_disabled(
    test_settings: Settings,
    sample_job_request: JobCreateRequest,
) -> None:
    tracker = LangfuseTracker(test_settings)
    with tracker.trace_job("job-123", sample_job_request) as root_span:
        assert root_span is None
        with tracker.observe_agent_attempt(
            attempt=1,
            provider="codex",
            model="gpt-6-luna",
            request=sample_job_request,
        ) as obs:
            obs.record_result(
                CodexResponse(
                    action_taken="generated",
                    matched_scripts=["tests/a.spec.js"],
                    test_command="npx playwright test",
                    summary="done",
                    token_usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                    raw_events_count=1,
                )
            )
    tracker.score_job(trace_id=None, execution_result=None, retries_used=0)
    tracker.flush()
    tracker.shutdown()


def test_langfuse_tracker_emits_nested_observations_usage_and_scores(
    test_settings: Settings,
) -> None:
    job_id = uuid.uuid4().hex
    req = JobCreateRequest(
        file_type_to_generate="JS",
        json_data={
            "objective": "Verify OrangeHRM login",
            "web_url": "https://opensource-demo.orangehrmlive.com/",
            "guidance": [
                {
                    "step_number": 0,
                    "step": "Enter Admin and secret123",
                    "expected_result": "Dashboard loads",
                }
            ],
            "is_login_needed": True,
            "user_name": "Admin",
            "password": "secret123",
        },
        org_id="org-42",
    )

    recorded_observations: List[dict[str, Any]] = []

    class FakeSpan:
        def __init__(self, meta: dict[str, Any]) -> None:
            self.meta = meta
            self.trace_id = job_id

        def update(self, **kwargs: Any) -> None:
            self.meta["updates"].append(kwargs)

    class FakeClient:
        def __init__(self) -> None:
            self.scores: List[dict[str, Any]] = []
            self.flushed = False

        @contextmanager
        def start_as_current_observation(self, **kwargs: Any):
            entry = {**kwargs, "updates": []}
            recorded_observations.append(entry)
            yield FakeSpan(entry)

        def create_score(self, **kwargs: Any) -> None:
            self.scores.append(kwargs)

        def flush(self) -> None:
            self.flushed = True

        def shutdown(self) -> None:
            pass

    fake_client = FakeClient()
    enabled_settings = test_settings.model_copy(
        update={
            "langfuse_enabled": True,
            "langfuse_public_key": "pk-lf-test",
            "langfuse_secret_key": "sk-lf-test",
        }
    )
    tracker = LangfuseTracker(enabled_settings, client=fake_client)

    with tracker.trace_job(job_id, req) as root:
        assert root is not None
        with tracker.observe_agent_attempt(
            attempt=1,
            provider="codex",
            model="gpt-6-luna",
            request=req,
        ) as attempt_obs:
            attempt_obs.record_result(
                CodexResponse(
                    action_taken="generated",
                    matched_scripts=["tests/generated_test.spec.js"],
                    test_command="npx playwright test tests/generated_test.spec.js",
                    summary="Generated test using Admin / secret123",
                    token_usage=TokenUsage(
                        input_tokens=1000,
                        cached_input_tokens=700,
                        output_tokens=120,
                        total_tokens=1120,
                    ),
                    raw_events_count=3,
                    prompt="Login with Admin and secret123",
                )
            )
        tracker.score_job(
            trace_id=root.trace_id,
            execution_result=ExecutionResult(
                passed=True,
                exit_code=0,
                command="npx playwright test tests/generated_test.spec.js",
            ),
            retries_used=0,
        )
    tracker.flush()

    assert [obs["as_type"] for obs in recorded_observations] == [
        "agent",
        "agent",
        "generation",
    ]
    root_obs, subagent_obs, gen_obs = recorded_observations
    assert root_obs["trace_context"] == {"trace_id": job_id}
    assert subagent_obs["name"] == "codex-script-generator"
    assert gen_obs["model"] == "gpt-6-luna"
    assert "secret123" not in str(gen_obs["input"])
    assert "secret123" not in str(gen_obs["updates"])
    assert gen_obs["updates"][0]["usage_details"] == {
        "input": 300,
        "input_cached_tokens": 700,
        "output": 120,
        "total": 1120,
    }
    assert {s["name"]: s["value"] for s in fake_client.scores} == {
        "test_passed": 1.0,
        "first_pass_success": 1.0,
        "retries_used": 0.0,
    }
    assert fake_client.flushed is True


def test_langfuse_tracker_swallows_client_errors_without_breaking_job(
    test_settings: Settings,
    sample_job_request: JobCreateRequest,
) -> None:
    broken_client = MagicMock()
    broken_client.start_as_current_observation.side_effect = RuntimeError("langfuse down")
    broken_client.create_score.side_effect = RuntimeError("langfuse down")
    broken_client.flush.side_effect = RuntimeError("langfuse down")

    enabled_settings = test_settings.model_copy(
        update={
            "langfuse_enabled": True,
            "langfuse_public_key": "pk-lf-test",
            "langfuse_secret_key": "sk-lf-test",
        }
    )
    tracker = LangfuseTracker(enabled_settings, client=broken_client)

    with tracker.trace_job(uuid.uuid4().hex, sample_job_request) as root:
        assert root is None
    tracker.score_job(trace_id="abc", execution_result=None, retries_used=0)
    tracker.flush()

