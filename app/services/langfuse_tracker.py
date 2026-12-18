import logging
import re
import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

from app.api.schemas import CodegenJsonData, ExecutionResult, JobCreateRequest, TokenUsage
from app.config import Settings

logger = logging.getLogger(__name__)

_HEX_TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_SENSITIVE_KEY_PARTS = ("password", "secret", "token", "api_key", "apikey", "authorization")


def _is_sensitive_key(key: str) -> bool:
    lower = key.lower()
    return any(part in lower for part in _SENSITIVE_KEY_PARTS)


def _mask_recursive(data: Any) -> Any:
    if isinstance(data, dict):
        return {
            k: ("***" if _is_sensitive_key(str(k)) and v else _mask_recursive(v))
            for k, v in data.items()
        }
    if isinstance(data, list):
        return [_mask_recursive(item) for item in data]
    return data


def _extract_secrets(request: JobCreateRequest) -> List[str]:
    secrets: List[str] = []
    if isinstance(request.json_data, CodegenJsonData):
        if request.json_data.password and request.json_data.password.strip():
            secrets.append(request.json_data.password.strip())
        for key, value in request.json_data.params.items():
            if value is not None and str(value).strip() and _is_sensitive_key(str(key)):
                secrets.append(str(value).strip())
    if isinstance(request.genai_params, dict):
        for key, value in request.genai_params.items():
            if value is not None and str(value).strip() and _is_sensitive_key(str(key)):
                secrets.append(str(value).strip())
    # Deduplicate longest-first so shorter tokens never partially mask longer ones.
    return sorted(set(secrets), key=len, reverse=True)


def redact_secrets(text: Optional[str], secrets: List[str]) -> Optional[str]:
    if text is None:
        return None
    redacted = text
    for secret in secrets:
        redacted = redacted.replace(secret, "***")
    return redacted


def sanitize_request_input(request: JobCreateRequest, secrets: List[str]) -> Dict[str, Any]:
    """Build a readable, secret-free trace input payload."""
    if isinstance(request.json_data, CodegenJsonData):
        steps = [
            {
                "step_number": step.step_number,
                "step": redact_secrets(step.step, secrets),
                "expected_result": redact_secrets(step.expected_result, secrets),
            }
            for step in request.json_data.guidance
        ]
        return {
            "objective": redact_secrets(request.json_data.objective, secrets),
            "web_url": request.json_data.web_url,
            "file_type_to_generate": request.file_type_to_generate,
            "framework": request.framework,
            "language": request.target_language,
            "is_login_needed": request.json_data.is_login_needed,
            "params": _mask_recursive(request.json_data.params),
            "steps": steps,
        }

    return {
        "target_environment": request.target_environment,
        "framework": request.framework,
        "language": request.target_language,
        "test_requirements": [
            req.model_dump() if hasattr(req, "model_dump") else redact_secrets(str(req), secrets)
            for req in request.test_requirements
        ],
        "scripting_instructions": redact_secrets(request.scripting_instructions, secrets),
    }


def to_langfuse_usage_details(token_usage: TokenUsage) -> Dict[str, int]:
    """Convert inclusive provider token counts into mutually exclusive Langfuse buckets."""
    uncached_input = max(token_usage.input_tokens - token_usage.cached_input_tokens, 0)
    details: Dict[str, int] = {
        "input": uncached_input,
        "output": token_usage.output_tokens,
        "total": token_usage.total_tokens,
    }
    if token_usage.cached_input_tokens > 0:
        details["input_cached_tokens"] = token_usage.cached_input_tokens
    return details


class _AttemptScope:
    """Handle passed to callers inside `observe_agent_attempt`."""

    def __init__(
        self,
        tracker: "LangfuseTracker",
        agent_span: Any,
        *,
        provider: str,
        model: str,
        attempt: int,
        secrets: List[str],
        fallback_input: Optional[str],
    ) -> None:
        self._tracker = tracker
        self._agent_span = agent_span
        self._provider = provider
        self._model = model
        self._attempt = attempt
        self._secrets = secrets
        self._fallback_input = fallback_input

    def record_result(self, response: Any) -> None:
        if self._tracker._client is None or self._agent_span is None:
            return
        try:
            prompt_text = redact_secrets(
                getattr(response, "prompt", None) or self._fallback_input,
                self._secrets,
            )
            summary = redact_secrets(getattr(response, "summary", ""), self._secrets)
            output_payload = {
                "action_taken": getattr(response, "action_taken", None),
                "matched_scripts": getattr(response, "matched_scripts", []),
                "test_command": getattr(response, "test_command", None),
                "summary": summary,
            }
            token_usage = getattr(response, "token_usage", None)
            usage_details = (
                to_langfuse_usage_details(token_usage)
                if isinstance(token_usage, TokenUsage)
                else None
            )

            with self._tracker._client.start_as_current_observation(
                as_type="generation",
                name=f"{self._provider}-completion",
                model=self._model,
                input=[{"role": "user", "content": prompt_text or ""}],
                metadata={
                    "provider": self._provider,
                    "attempt": self._attempt,
                    "raw_events_count": getattr(response, "raw_events_count", 0),
                },
            ) as gen:
                gen.update(
                    output=output_payload,
                    usage_details=usage_details,
                )

            self._agent_span.update(output=output_payload)
        except Exception as exc:
            logger.warning("Failed to record Langfuse generation details: %s", exc)


class LangfuseTracker:
    """Fail-safe Langfuse v5 OpenTelemetry tracing wrapper for scripting jobs."""

    def __init__(self, settings: Settings, client: Any = None) -> None:
        self.settings = settings
        self._client = client
        self._init_attempted = client is not None
        self._lock = threading.Lock()

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._init_attempted or not self.settings.is_langfuse_configured:
            return None

        with self._lock:
            if self._init_attempted:
                return self._client
            self._init_attempted = True
            try:
                from langfuse import Langfuse

                pub = self.settings.langfuse_public_key.get_secret_value()  # type: ignore[union-attr]
                sec = self.settings.langfuse_secret_key.get_secret_value()  # type: ignore[union-attr]
                self._client = Langfuse(
                    public_key=pub,
                    secret_key=sec,
                    base_url=self.settings.resolved_langfuse_base_url,
                    environment=self.settings.langfuse_environment,
                    release=self.settings.langfuse_release,
                    mask=_mask_recursive,
                )
            except Exception as exc:
                logger.warning("Langfuse initialization failed; tracing disabled: %s", exc)
                self._client = None
        return self._client

    @contextmanager
    def trace_job(self, job_id: str, request: JobCreateRequest) -> Iterator[Any]:
        client = self._ensure_client()
        if client is None:
            yield None
            return

        secrets = _extract_secrets(request)
        sanitized_input = sanitize_request_input(request, secrets)
        trace_context = {"trace_id": job_id} if _HEX_TRACE_ID_RE.match(job_id) else None
        tags = [
            self.settings.agent_provider,
            request.target_language,
            request.framework,
        ]
        metadata: Dict[str, Any] = {
            "job_id": job_id,
            "provider": self.settings.agent_provider,
            "language": request.target_language,
            "framework": request.framework,
        }
        if request.org_id:
            metadata["org_id"] = request.org_id

        cm_root = None
        cm_attrs = None
        root_span = None
        try:
            from langfuse import propagate_attributes

            cm_root = client.start_as_current_observation(
                as_type="agent",
                name="test-script-generation",
                trace_context=trace_context,
                input=sanitized_input,
                metadata=metadata,
            )
            root_span = cm_root.__enter__()
            cm_attrs = propagate_attributes(
                user_id=request.org_id,
                session_id=job_id,
                tags=tags,
                trace_name="test-script-generation",
                metadata=metadata,
            )
            cm_attrs.__enter__()
        except Exception as exc:
            logger.warning("Langfuse trace_job setup failed: %s", exc)
            if cm_attrs is not None:
                try:
                    cm_attrs.__exit__(None, None, None)
                except Exception:
                    pass
            if cm_root is not None:
                try:
                    cm_root.__exit__(None, None, None)
                except Exception:
                    pass
            yield None
            return

        try:
            yield root_span
        except Exception as exc:
            try:
                root_span.update(
                    level="ERROR",
                    status_message=redact_secrets(str(exc), secrets),
                )
            except Exception:
                pass
            for cm in (cm_attrs, cm_root):
                try:
                    cm.__exit__(type(exc), exc, exc.__traceback__)
                except Exception:
                    pass
            raise
        else:
            for cm in (cm_attrs, cm_root):
                try:
                    cm.__exit__(None, None, None)
                except Exception as exc:
                    logger.warning("Langfuse trace_job close failed: %s", exc)

    @contextmanager
    def observe_step(
        self,
        name: str,
        *,
        as_type: str = "span",
        input_data: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Any]:
        client = self._ensure_client()
        if client is None:
            yield None
            return

        span = None
        try:
            cm = client.start_as_current_observation(
                as_type=as_type,  # type: ignore[arg-type]
                name=name,
                input=_mask_recursive(input_data) if input_data is not None else None,
                metadata=metadata,
            )
            span = cm.__enter__()
        except Exception as exc:
            logger.warning("Langfuse observe_step '%s' failed to start: %s", name, exc)
            yield None
            return

        try:
            yield span
        except Exception as exc:
            try:
                span.update(level="ERROR", status_message=str(exc))
            except Exception:
                pass
            try:
                cm.__exit__(type(exc), exc, exc.__traceback__)
            except Exception:
                pass
            raise
        else:
            try:
                cm.__exit__(None, None, None)
            except Exception as exc:
                logger.warning("Langfuse observe_step '%s' failed to close: %s", name, exc)

    @contextmanager
    def observe_agent_attempt(
        self,
        *,
        attempt: int,
        provider: str,
        model: str,
        request: JobCreateRequest,
        failure_context: Optional[str] = None,
        aria_snapshot: Optional[str] = None,
        use_playwright_mcp: bool = False,
    ) -> Iterator[_AttemptScope]:
        secrets = _extract_secrets(request)
        name = (
            f"{provider}-script-generator"
            if attempt == 1
            else f"{provider}-script-fixer-retry-{attempt - 1}"
        )
        attempt_input: Dict[str, Any] = {
            "attempt": attempt,
            "model": model,
            "target_environment": request.target_environment,
            "use_playwright_mcp": use_playwright_mcp,
        }
        if failure_context:
            attempt_input["failure_context"] = redact_secrets(failure_context, secrets)
        if aria_snapshot:
            attempt_input["aria_snapshot"] = redact_secrets(aria_snapshot, secrets)

        with self.observe_step(
            name,
            as_type="agent",
            input_data=attempt_input,
            metadata={
                "attempt": attempt,
                "provider": provider,
                "model": model,
                "use_playwright_mcp": use_playwright_mcp,
            },
        ) as agent_span:
            yield _AttemptScope(
                self,
                agent_span,
                provider=provider,
                model=model,
                attempt=attempt,
                secrets=secrets,
                fallback_input=redact_secrets(
                    request.json_data.objective
                    if isinstance(request.json_data, CodegenJsonData)
                    else request.scripting_instructions,
                    secrets,
                ),
            )

    def score_job(
        self,
        *,
        trace_id: Optional[str],
        execution_result: Optional[ExecutionResult],
        retries_used: int,
    ) -> None:
        client = self._ensure_client()
        if client is None or not trace_id:
            return
        try:
            if execution_result is not None:
                client.create_score(
                    trace_id=trace_id,
                    name="test_passed",
                    value=1.0 if execution_result.passed else 0.0,
                    data_type="BOOLEAN",
                    comment=f"exit_code={execution_result.exit_code}",
                )
                client.create_score(
                    trace_id=trace_id,
                    name="first_pass_success",
                    value=1.0 if (execution_result.passed and retries_used == 0) else 0.0,
                    data_type="BOOLEAN",
                )
            client.create_score(
                trace_id=trace_id,
                name="retries_used",
                value=float(retries_used),
                data_type="NUMERIC",
            )
        except Exception as exc:
            logger.warning("Failed to record Langfuse scores: %s", exc)

    def flush(self) -> None:
        if self._client is None:
            return
        try:
            self._client.flush()
        except Exception as exc:
            logger.warning("Langfuse flush failed: %s", exc)

    def shutdown(self) -> None:
        if self._client is None:
            return
        try:
            self._client.shutdown()
        except Exception as exc:
            logger.warning("Langfuse shutdown failed: %s", exc)
