from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
from pydantic import SecretStr

from app.api.schemas import JobCreateRequest
from app.config import Settings
from app.services.llm_gateway_adapter import (
    LlmGatewayAdapter,
    LlmGatewayExecutionError,
)


def _gateway_settings(test_settings: Settings, **overrides) -> Settings:
    defaults = {
        "agent_provider": "llm_gateway",
        "llm_gateway_url": "https://llmgateway.qburst.build",
        "llm_gateway_completion_path": "/v1/chat/completions",
        "llm_gateway_api_key": SecretStr("gw-secret-key"),
        "llm_gateway_model": "gpt-5-mini",
    }
    defaults.update(overrides)
    return test_settings.model_copy(update=defaults)


def test_run_gateway_writes_script_and_maps_tokens(
    test_settings: Settings,
    sample_job_request: JobCreateRequest,
    tmp_path: Path,
) -> None:
    settings = _gateway_settings(test_settings)
    adapter = LlmGatewayAdapter(settings)

    script_body = (
        "const { test, expect } = require('@playwright/test');\n"
        "test('login', async ({ page }) => {\n"
        "  await page.goto('https://www.saucedemo.com');\n"
        "});\n"
    )
    mock_response = MagicMock(
        status_code=200,
        json=MagicMock(
            return_value={
                "choices": [
                    {
                        "message": {
                            "content": (
                                f"```javascript\n{script_body}```\n\n"
                                "```json\n"
                                '{"action_taken": "generated", '
                                '"matched_scripts": ["tests/generated_test.spec.js"], '
                                '"test_command": "npx playwright test tests/generated_test.spec.js", '
                                '"summary": "Generated SauceDemo login test"}\n'
                                "```"
                            )
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 1800,
                    "completion_tokens": 220,
                    "total_tokens": 2020,
                    "prompt_tokens_details": {"cached_tokens": 600},
                },
            }
        ),
    )

    with patch("app.services.llm_gateway_adapter.httpx.post", return_value=mock_response) as post_mock:
        res = adapter.run_codex(tmp_path, sample_job_request)

    assert res.action_taken == "generated"
    assert res.matched_scripts == ["tests/generated_test.spec.js"]
    assert res.test_command == "npx playwright test tests/generated_test.spec.js"
    assert res.summary == "Generated SauceDemo login test"
    assert res.token_usage.input_tokens == 1800
    assert res.token_usage.cached_input_tokens == 600
    assert res.token_usage.output_tokens == 220
    assert res.token_usage.total_tokens == 2020

    written = (tmp_path / "tests" / "generated_test.spec.js").read_text(encoding="utf-8")
    assert written == script_body

    call_args = post_mock.call_args
    assert call_args.args[0] == "https://llmgateway.qburst.build/v1/chat/completions"
    assert call_args.kwargs["headers"]["Authorization"] == "Bearer gw-secret-key"
    assert call_args.kwargs["json"]["model"] == "gpt-5-mini"


def test_run_gateway_includes_current_script_on_retry_and_uses_genai_fallback(
    test_settings: Settings,
    sample_job_request: JobCreateRequest,
    tmp_path: Path,
) -> None:
    settings = _gateway_settings(
        test_settings,
        llm_gateway_url=None,
        llm_gateway_api_key=None,
        llm_gateway_model="",
    )
    req = sample_job_request.model_copy(
        update={
            "genai_params": {
                "host_url": "https://gateway.example.com/",
                "ai_token": "per-request-token",
                "supporting_models": ["gpt-5-mini"],
            }
        }
    )
    (tmp_path / "tests").mkdir(parents=True)
    (tmp_path / "tests" / "generated_test.spec.js").write_text("// old broken test\n", encoding="utf-8")

    mock_response = MagicMock(
        status_code=200,
        json=MagicMock(
            return_value={
                "choices": [
                    {
                        "message": {
                            "content": "```js\n// fixed test\n```\n```json\n{\"summary\": \"fixed\"}\n```"
                        }
                    }
                ],
                "usage": {"prompt_tokens": 500, "completion_tokens": 50},
            }
        ),
    )

    adapter = LlmGatewayAdapter(settings)
    with patch("app.services.llm_gateway_adapter.httpx.post", return_value=mock_response) as post_mock:
        res = adapter.run_codex(
            tmp_path,
            req,
            failure_context="Error: locator not found",
            failure_dom_html='<button class="btn">Login</button>',
        )

    assert res.summary == "fixed"
    user_prompt = post_mock.call_args.kwargs["json"]["messages"][1]["content"]
    assert "Current Test File on Disk (`tests/generated_test.spec.js`):" in user_prompt
    assert "// old broken test" in user_prompt
    assert '<button class="btn">Login</button>' in user_prompt
    assert post_mock.call_args.args[0] == "https://gateway.example.com/v1/chat/completions"
    assert post_mock.call_args.kwargs["headers"]["Authorization"] == "Bearer per-request-token"
    assert post_mock.call_args.kwargs["json"]["model"] == "gpt-5-mini"


def test_run_gateway_routes_gemini_models_to_generate_content(
    test_settings: Settings,
    sample_job_request: JobCreateRequest,
    tmp_path: Path,
) -> None:
    settings = _gateway_settings(
        test_settings,
        llm_gateway_model="gemini-2.5-flash",
    )
    adapter = LlmGatewayAdapter(settings)
    script_body = "const { test } = require('@playwright/test');\ntest('ok', async () => {});\n"

    mock_response = MagicMock(
        status_code=200,
        json=MagicMock(
            return_value={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "internal thought", "thought": True},
                                {
                                    "text": (
                                        f"```javascript\n{script_body}```\n"
                                        '```json\n{"action_taken": "generated", '
                                        '"matched_scripts": ["tests/generated_test.spec.js"], '
                                        '"test_command": "npx playwright test tests/generated_test.spec.js", '
                                        '"summary": "Generated with Gemini gateway"}\n```'
                                    )
                                },
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 1200,
                    "cachedContentTokenCount": 400,
                    "candidatesTokenCount": 180,
                    "thoughtsTokenCount": 20,
                    "totalTokenCount": 1400,
                },
            }
        ),
    )

    with patch("app.services.llm_gateway_adapter.httpx.post", return_value=mock_response) as post_mock:
        res = adapter.run_codex(tmp_path, sample_job_request)

    assert res.summary == "Generated with Gemini gateway"
    assert res.token_usage.input_tokens == 1200
    assert res.token_usage.cached_input_tokens == 400
    assert res.token_usage.output_tokens == 200
    assert res.token_usage.total_tokens == 1400
    assert (tmp_path / "tests" / "generated_test.spec.js").read_text(encoding="utf-8") == script_body

    call_args = post_mock.call_args
    assert (
        call_args.args[0]
        == "https://llmgateway.qburst.build/v1beta/models/gemini-2.5-flash:generateContent"
    )
    assert call_args.kwargs["params"] == {"key": "gw-secret-key"}
    assert "Authorization" not in call_args.kwargs["headers"]
    assert call_args.kwargs["json"]["contents"][0]["role"] == "user"


def test_run_gateway_error_cases(
    test_settings: Settings,
    sample_job_request: JobCreateRequest,
    tmp_path: Path,
) -> None:
    adapter = LlmGatewayAdapter(_gateway_settings(test_settings))

    with patch(
        "app.services.llm_gateway_adapter.httpx.post",
        side_effect=httpx.TimeoutException("timed out"),
    ):
        with pytest.raises(LlmGatewayExecutionError, match="timed out"):
            adapter.run_codex(tmp_path, sample_job_request)

    bad_status = MagicMock(status_code=502, text="Bad Gateway")
    with patch("app.services.llm_gateway_adapter.httpx.post", return_value=bad_status):
        with pytest.raises(LlmGatewayExecutionError, match="HTTP 502"):
            adapter.run_codex(tmp_path, sample_job_request)

    no_code = MagicMock(
        status_code=200,
        json=MagicMock(
            return_value={"choices": [{"message": {"content": "No code fence here"}}]}
        ),
    )
    with patch("app.services.llm_gateway_adapter.httpx.post", return_value=no_code):
        with pytest.raises(LlmGatewayExecutionError, match="code block"):
            adapter.run_codex(tmp_path, sample_job_request)


def test_llm_gateway_disables_playwright_mcp_flag(test_settings: Settings) -> None:
    settings = _gateway_settings(
        test_settings,
        enable_playwright_mcp=True,
        playwright_mcp_mode="always",
    )
    assert settings.active_model == "gpt-5-mini"
    assert settings.should_use_playwright_mcp(1) is False
    assert settings.should_use_playwright_mcp(2) is False

