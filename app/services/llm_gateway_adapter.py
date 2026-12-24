import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.api.schemas import JobCreateRequest, TokenUsage
from app.config import Settings
from app.services.agent_base import (
    CodexResponse,
    build_response_from_text,
    build_scripting_prompt,
)


class LlmGatewayExecutionError(RuntimeError):
    """Raised when an LLM Gateway HTTP call fails, times out, or returns no script."""


_CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", flags=re.DOTALL)


def _default_file_and_cmd(language: str) -> Tuple[str, str, str]:
    if language == "python":
        return "tests/test_generated.py", "pytest tests/test_generated.py", "python"
    if language == "typescript":
        return "tests/generated_test.spec.ts", "npx playwright test tests/generated_test.spec.ts", "typescript"
    return "tests/generated_test.spec.js", "npx playwright test tests/generated_test.spec.js", "javascript"


def _extract_code_block(text: str, language: str) -> Optional[str]:
    """Extract the generated test script code fence, ignoring trailing JSON metadata blocks."""
    preferred_tags = {
        "python": {"python", "py"},
        "typescript": {"typescript", "ts"},
        "javascript": {"javascript", "js"},
    }.get(language, {"javascript", "js"})

    matches = _CODE_FENCE_RE.findall(text or "")
    for lang_tag, body in matches:
        if lang_tag.strip().lower() in preferred_tags and body.strip():
            return body.rstrip() + "\n"

    for lang_tag, body in matches:
        tag = lang_tag.strip().lower()
        if tag != "json" and body.strip():
            return body.rstrip() + "\n"

    return None


def _is_gemini_model(model: str) -> bool:
    return "gemini" in (model or "").lower()


def _extract_gemini_content(payload: Dict[str, Any]) -> str:
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise LlmGatewayExecutionError("Gemini gateway response missing 'candidates' field")
    first = candidates[0] if isinstance(candidates[0], dict) else {}
    content = first.get("content") if isinstance(first.get("content"), dict) else {}
    parts = content.get("parts")
    if not isinstance(parts, list) or not parts:
        raise LlmGatewayExecutionError("Gemini gateway response missing content parts")
    texts = [
        part["text"]
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str) and not part.get("thought")
    ]
    if not texts:
        texts = [
            part["text"]
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
    if not texts:
        raise LlmGatewayExecutionError("Gemini gateway response contained no text parts")
    return "\n".join(texts)


def _extract_gemini_token_usage(payload: Dict[str, Any]) -> TokenUsage:
    meta = payload.get("usageMetadata")
    if not isinstance(meta, dict):
        return TokenUsage()
    prompt_tokens = int(meta.get("promptTokenCount") or 0)
    cached_tokens = int(meta.get("cachedContentTokenCount") or 0)
    candidates_tokens = int(meta.get("candidatesTokenCount") or 0)
    thoughts_tokens = int(meta.get("thoughtsTokenCount") or 0)
    output_tokens = candidates_tokens + thoughts_tokens
    total_tokens = int(meta.get("totalTokenCount") or (prompt_tokens + output_tokens))
    return TokenUsage(
        input_tokens=prompt_tokens,
        cached_input_tokens=cached_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def _extract_message_content(payload: Dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LlmGatewayExecutionError("LLM Gateway response missing 'choices' field")
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
        return "\n".join(parts)
    raise LlmGatewayExecutionError("LLM Gateway response missing message content")


def _extract_token_usage(payload: Dict[str, Any]) -> TokenUsage:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return TokenUsage()

    prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    details = usage.get("prompt_tokens_details")
    cached_tokens = 0
    if isinstance(details, dict):
        cached_tokens = int(details.get("cached_tokens") or 0)
    else:
        cached_tokens = int(usage.get("cached_input_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    return TokenUsage(
        input_tokens=prompt_tokens,
        cached_input_tokens=cached_tokens,
        output_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


class LlmGatewayAdapter:
    """Adapter for invoking an OpenAI-compatible LLM Gateway directly over HTTP."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _resolve_endpoint_and_auth(
        self,
        request: JobCreateRequest,
    ) -> Tuple[str, str, str]:
        genai = request.genai_params if isinstance(request.genai_params, dict) else {}

        host_url = (self.settings.llm_gateway_url or genai.get("host_url") or "").strip()
        if not host_url:
            raise LlmGatewayExecutionError(
                "LLM_GATEWAY_URL is not configured (and request.genai_params.host_url is empty)"
            )

        api_key = ""
        if self.settings.llm_gateway_api_key is not None:
            api_key = self.settings.llm_gateway_api_key.get_secret_value().strip()
        if not api_key and isinstance(genai.get("ai_token"), str):
            api_key = genai["ai_token"].strip()
        if not api_key:
            raise LlmGatewayExecutionError(
                "LLM_GATEWAY_API_KEY is not configured (and request.genai_params.ai_token is empty)"
            )

        model = (self.settings.llm_gateway_model or "").strip()
        if not model:
            supporting = genai.get("supporting_models")
            if isinstance(supporting, list) and supporting and isinstance(supporting[0], str):
                model = supporting[0].strip()
        if not model:
            raise LlmGatewayExecutionError("LLM_GATEWAY_MODEL is not configured")

        if _is_gemini_model(model):
            normalized_model = model.removeprefix("models/")
            if host_url.rstrip("/").endswith(":generateContent"):
                endpoint = host_url.rstrip("/")
            else:
                endpoint = f"{host_url.rstrip('/')}/v1beta/models/{normalized_model}:generateContent"
            return endpoint, api_key, normalized_model

        path = (self.settings.llm_gateway_completion_path or "/v1/chat/completions").strip()
        if host_url.rstrip("/").endswith(path.rstrip("/")):
            endpoint = host_url.rstrip("/")
        else:
            endpoint = f"{host_url.rstrip('/')}/{path.lstrip('/')}"
        return endpoint, api_key, model

    def build_prompt(
        self,
        request: JobCreateRequest,
        failure_context: Optional[str] = None,
        aria_snapshot: Optional[str] = None,
        use_playwright_mcp: bool = False,
        previous_failures: Optional[List[str]] = None,
        failure_dom_html: Optional[str] = None,
        verified_script: Optional[str] = None,
        batch_info: Optional[Tuple[int, int]] = None,
        current_script: Optional[str] = None,
    ) -> str:
        base_prompt = build_scripting_prompt(
            request,
            failure_context=failure_context,
            aria_snapshot=aria_snapshot,
            use_playwright_mcp=False,
            previous_failures=previous_failures,
            failure_dom_html=failure_dom_html,
            verified_script=verified_script,
            batch_info=batch_info,
        )
        default_file, _, code_lang = _default_file_and_cmd(request.target_language)
        extra_parts: List[str] = []
        if current_script and failure_context:
            extra_parts.extend(
                [
                    "",
                    f"Current Test File on Disk (`{default_file}`):",
                    f"```{code_lang}",
                    current_script.rstrip(),
                    "```",
                ]
            )
        extra_parts.extend(
            [
                "",
                "Output Format (HTTP Gateway Mode — no file editing tools are available):",
                f"1. Output the COMPLETE runnable contents of `{default_file}` inside a single ```{code_lang} code block.",
                "2. Immediately after the code block, output the single trailing ```json summary block described above.",
            ]
        )
        return base_prompt + "\n" + "\n".join(extra_parts)

    def run_codex(
        self,
        workspace: Path,
        request: JobCreateRequest,
        failure_context: Optional[str] = None,
        aria_snapshot: Optional[str] = None,
        use_playwright_mcp: bool = False,
        previous_failures: Optional[List[str]] = None,
        failure_dom_html: Optional[str] = None,
        verified_script: Optional[str] = None,
        batch_info: Optional[Tuple[int, int]] = None,
    ) -> CodexResponse:
        """Uniform adapter entrypoint used by JobOrchestrator."""
        return self.run_gateway(
            workspace,
            request,
            failure_context=failure_context,
            aria_snapshot=aria_snapshot,
            use_playwright_mcp=use_playwright_mcp,
            previous_failures=previous_failures,
            failure_dom_html=failure_dom_html,
            verified_script=verified_script,
            batch_info=batch_info,
        )

    def run_gateway(
        self,
        workspace: Path,
        request: JobCreateRequest,
        failure_context: Optional[str] = None,
        aria_snapshot: Optional[str] = None,
        use_playwright_mcp: bool = False,
        previous_failures: Optional[List[str]] = None,
        failure_dom_html: Optional[str] = None,
        verified_script: Optional[str] = None,
        batch_info: Optional[Tuple[int, int]] = None,
    ) -> CodexResponse:
        endpoint, api_key, model = self._resolve_endpoint_and_auth(request)
        default_file, default_cmd, _ = _default_file_and_cmd(request.target_language)

        current_script: Optional[str] = None
        existing_path = workspace / default_file
        if failure_context and existing_path.is_file():
            try:
                current_script = existing_path.read_text(encoding="utf-8")
            except OSError:
                current_script = None

        prompt = self.build_prompt(
            request,
            failure_context=failure_context,
            aria_snapshot=aria_snapshot,
            use_playwright_mcp=use_playwright_mcp,
            previous_failures=previous_failures,
            failure_dom_html=failure_dom_html,
            verified_script=verified_script,
            batch_info=batch_info,
            current_script=current_script,
        )

        system_instruction = (
            "You are an expert QA Automation Engineer. Return the complete standalone "
            "test script in a single fenced code block followed by the required JSON summary block."
        )
        is_gemini = _is_gemini_model(model)
        if is_gemini:
            headers = {"Content-Type": "application/json"}
            params: Optional[Dict[str, str]] = {"key": api_key}
            body: Dict[str, Any] = {
                "systemInstruction": {"parts": [{"text": system_instruction}]},
                "contents": [
                    {
                        "role": "user",
                        "parts": [{"text": prompt}],
                    }
                ],
            }
        else:
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            params = None
            body = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt},
                ],
            }

        try:
            post_kwargs: Dict[str, Any] = {
                "headers": headers,
                "json": body,
                "timeout": self.settings.llm_gateway_timeout_seconds,
            }
            if params is not None:
                post_kwargs["params"] = params
            response = httpx.post(endpoint, **post_kwargs)
        except httpx.TimeoutException as exc:
            raise LlmGatewayExecutionError(
                f"LLM Gateway request timed out after {self.settings.llm_gateway_timeout_seconds}s"
            ) from exc
        except httpx.HTTPError as exc:
            raise LlmGatewayExecutionError(f"LLM Gateway HTTP request failed: {exc}") from exc

        if response.status_code != 200:
            raise LlmGatewayExecutionError(
                f"LLM Gateway returned HTTP {response.status_code}: {response.text[:500]}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise LlmGatewayExecutionError(
                f"LLM Gateway returned invalid JSON: {response.text[:300]}"
            ) from exc

        if not isinstance(payload, dict):
            raise LlmGatewayExecutionError("LLM Gateway response must be a JSON object")
        if payload.get("error") or payload.get("detail"):
            err = payload.get("error") or payload.get("detail")
            raise LlmGatewayExecutionError(f"LLM Gateway error: {err}")

        if is_gemini:
            content = _extract_gemini_content(payload)
            token_usage = _extract_gemini_token_usage(payload)
        else:
            content = _extract_message_content(payload)
            token_usage = _extract_token_usage(payload)
        code = _extract_code_block(content, request.target_language)
        if not code:
            raise LlmGatewayExecutionError(
                "LLM Gateway response did not include a fenced test script code block"
            )

        codex_res = build_response_from_text(
            content,
            token_usage=token_usage,
            raw_events_count=1,
            prompt=prompt,
        )
        target_rel = self._resolve_target_path(codex_res.matched_scripts, default_file)
        target_abs = (workspace / target_rel).resolve()
        try:
            target_abs.relative_to(workspace.resolve())
        except ValueError:
            target_rel = default_file
            target_abs = (workspace / default_file).resolve()

        target_abs.parent.mkdir(parents=True, exist_ok=True)
        target_abs.write_text(code, encoding="utf-8")

        codex_res.action_taken = codex_res.action_taken or "generated"
        codex_res.matched_scripts = [target_rel]
        if not codex_res.test_command:
            codex_res.test_command = default_cmd
        return codex_res

    @staticmethod
    def _resolve_target_path(matched_scripts: List[str], default_file: str) -> str:
        for candidate in matched_scripts:
            normalized = candidate.strip().lstrip("./")
            if normalized and not normalized.startswith("/") and ".." not in Path(normalized).parts:
                return normalized
        return default_file

