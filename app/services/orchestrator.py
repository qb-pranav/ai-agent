import logging
from typing import Dict, List, Optional, Tuple, Union

from app.api.schemas import (
    ExecutionResult,
    GeneratedFileInfo,
    JobCreateRequest,
    JobStatus,
    TestRequirement,
    TokenUsage,
)
from app.config import Settings
from app.db.repository import JobRepository
from app.services.codex_adapter import CodexAdapter
from app.services.gemini_adapter import GeminiAdapter
from app.services.langfuse_tracker import LangfuseTracker
from app.services.llm_gateway_adapter import LlmGatewayAdapter
from app.services.reporting import merge_token_usage
from app.services.script_validator import ScriptValidator
from app.services.workspace_manager import WorkspaceManager

logger = logging.getLogger(__name__)

AgentAdapter = Union[CodexAdapter, GeminiAdapter, LlmGatewayAdapter]


def build_agent_adapter(settings: Settings) -> AgentAdapter:
    if settings.agent_provider == "gemini":
        return GeminiAdapter(settings)
    if settings.agent_provider == "llm_gateway":
        return LlmGatewayAdapter(settings)
    return CodexAdapter(settings)


class JobOrchestrator:
    """Coordinates standalone workspace setup, AI CLI execution, validation, and test runs."""

    def __init__(
        self,
        settings: Settings,
        repository: JobRepository,
        workspace_manager: Optional[WorkspaceManager] = None,
        codex_adapter: Optional[AgentAdapter] = None,
        script_validator: Optional[ScriptValidator] = None,
        langfuse_tracker: Optional[LangfuseTracker] = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.workspace_manager = workspace_manager or WorkspaceManager(settings)
        self.codex_adapter = codex_adapter or build_agent_adapter(settings)
        self.script_validator = script_validator or ScriptValidator(settings)
        self.langfuse_tracker = langfuse_tracker or LangfuseTracker(settings)

    def execute_job(self, job_id: str, request: JobCreateRequest) -> None:
        total_tokens = TokenUsage()
        retries_used = 0
        changed_files: list[GeneratedFileInfo] = []
        execution_result: Optional[ExecutionResult] = None
        generated_code: Optional[str] = None
        selectors: Dict[str, str] = {}

        with self.langfuse_tracker.trace_job(job_id, request) as root_span:
            try:
                with self.langfuse_tracker.observe_step(
                    "workspace-setup",
                    as_type="span",
                    input_data={"job_id": job_id, "language": request.target_language},
                ) as ws_span:
                    workspace_dir = self.workspace_manager.prepare_workspace(
                        job_id=job_id,
                        language=request.target_language,
                    )
                    before_snapshot = self.workspace_manager.snapshot_files(workspace_dir)
                    if ws_span is not None:
                        ws_span.update(
                            output={
                                "workspace_dir": str(workspace_dir),
                                "scaffolded_files": len(before_snapshot),
                            }
                        )

                run_framework = "pytest" if request.target_language == "python" else request.framework
                base_url = request.base_url or (
                    request.target_environment
                    if request.target_environment and request.target_environment.startswith(("http://", "https://"))
                    else None
                )
                batches = self._build_request_batches(request)
                total_batches = len(batches)
                batches_completed = 0
                verified_script: Optional[str] = None
                test_command: Optional[str] = request.test_command
                codex_res = None

                for batch_idx, batch_request in enumerate(batches, start=1):
                    batch_info = (batch_idx, total_batches) if total_batches > 1 else None
                    if total_batches > 1:
                        logger.info(
                            "Job %s starting batch %d/%d",
                            job_id,
                            batch_idx,
                            total_batches,
                        )

                    use_mcp_attempt_1 = self.settings.should_use_playwright_mcp(1)
                    with self.langfuse_tracker.observe_agent_attempt(
                        attempt=1,
                        provider=self.settings.agent_provider,
                        model=self.settings.active_model,
                        request=batch_request,
                        use_playwright_mcp=use_mcp_attempt_1,
                    ) as attempt_obs:
                        codex_res = self.codex_adapter.run_codex(
                            workspace_dir,
                            batch_request,
                            use_playwright_mcp=use_mcp_attempt_1,
                            verified_script=verified_script,
                            batch_info=batch_info,
                        )
                        attempt_obs.record_result(codex_res)
                    total_tokens = merge_token_usage(total_tokens, codex_res.token_usage)

                    changed_files, generated_code, selectors = self._validate_traced_files(
                        workspace_dir=workspace_dir,
                        before_snapshot=before_snapshot,
                        matched_scripts=codex_res.matched_scripts,
                        attempt=1,
                    )

                    test_command = request.test_command or codex_res.test_command or test_command
                    execution_result = self._run_traced_tests(
                        workspace_dir=workspace_dir,
                        command=test_command,
                        framework=run_framework,
                        base_url=base_url,
                        attempt=1,
                    )

                    batch_retries = 0
                    failure_history: list[str] = []
                    while not execution_result.passed and batch_retries < self.settings.max_retries:
                        batch_retries += 1
                        retries_used += 1
                        logger.info(
                            "Job %s%s retrying AI fix (%d/%d)",
                            job_id,
                            f" batch {batch_idx}/{total_batches}" if total_batches > 1 else "",
                            batch_retries,
                            self.settings.max_retries,
                        )
                        with self.langfuse_tracker.observe_step(
                            "failure-aria-snapshot",
                            as_type="retriever",
                            input_data={
                                "attempt": batch_retries,
                                "base_url": base_url,
                                **({"batch": batch_idx, "total_batches": total_batches} if total_batches > 1 else {}),
                            },
                        ) as aria_span:
                            raw_snapshot = self.script_validator.capture_failure_aria_snapshot(
                                repo_dir=workspace_dir,
                                execution_result=execution_result,
                                base_url=base_url,
                            )
                            aria_snapshot = (
                                raw_snapshot.strip()
                                if isinstance(raw_snapshot, str) and raw_snapshot.strip()
                                else None
                            )
                            raw_dom = self.script_validator.capture_failure_dom_snippet(
                                repo_dir=workspace_dir,
                                execution_result=execution_result,
                            )
                            failure_dom_html = (
                                raw_dom.strip()
                                if isinstance(raw_dom, str) and raw_dom.strip()
                                else None
                            )
                            if aria_span is not None:
                                aria_span.update(
                                    output={
                                        "captured": aria_snapshot is not None,
                                        "chars": len(aria_snapshot) if aria_snapshot else 0,
                                        "dom_captured": failure_dom_html is not None,
                                        "dom_chars": len(failure_dom_html) if failure_dom_html else 0,
                                    }
                                )
                        if aria_snapshot:
                            execution_result.aria_snapshot = aria_snapshot

                        retry_attempt = batch_retries + 1
                        use_mcp_retry = self.settings.should_use_playwright_mcp(retry_attempt)
                        with self.langfuse_tracker.observe_agent_attempt(
                            attempt=retry_attempt,
                            provider=self.settings.agent_provider,
                            model=self.settings.active_model,
                            request=batch_request,
                            failure_context=execution_result.output_summary,
                            aria_snapshot=aria_snapshot,
                            use_playwright_mcp=use_mcp_retry,
                        ) as retry_obs:
                            codex_res = self.codex_adapter.run_codex(
                                workspace_dir,
                                batch_request,
                                failure_context=execution_result.output_summary,
                                aria_snapshot=aria_snapshot,
                                use_playwright_mcp=use_mcp_retry,
                                previous_failures=list(failure_history) or None,
                                failure_dom_html=failure_dom_html,
                                verified_script=None,
                                batch_info=batch_info,
                            )
                            retry_obs.record_result(codex_res)
                        failure_history.append(
                            self._summarize_failure_line(batch_retries, execution_result.output_summary)
                        )
                        total_tokens = merge_token_usage(total_tokens, codex_res.token_usage)

                        changed_files, generated_code, selectors = self._validate_traced_files(
                            workspace_dir=workspace_dir,
                            before_snapshot=before_snapshot,
                            matched_scripts=codex_res.matched_scripts,
                            attempt=retry_attempt,
                        )

                        test_command = request.test_command or codex_res.test_command or test_command
                        execution_result = self._run_traced_tests(
                            workspace_dir=workspace_dir,
                            command=test_command,
                            framework=run_framework,
                            base_url=base_url,
                            attempt=retry_attempt,
                        )

                    if execution_result.passed:
                        batches_completed += 1
                        verified_script = generated_code
                    else:
                        break

                assert codex_res is not None
                assert execution_result is not None

                final_status = (
                    JobStatus.COMPLETED if execution_result.passed else JobStatus.FAILED
                )
                error_msg = (
                    None
                    if execution_result.passed
                    else f"Tests failed with exit code {execution_result.exit_code}"
                )

                self.repository.complete_job(
                    job_id,
                    status=final_status,
                    action_taken=codex_res.action_taken,
                    matched_scripts=codex_res.matched_scripts,
                    generated_files=changed_files,
                    generated_code=generated_code,
                    selectors=selectors,
                    execution_result=execution_result,
                    token_usage=total_tokens,
                    retries_used=retries_used,
                    error=error_msg,
                    metadata={
                        "codex_summary": codex_res.summary,
                        "batches_total": total_batches,
                        "batches_completed": batches_completed,
                    },
                )
                if root_span is not None:
                    root_span.update(
                        output={
                            "status": final_status.value,
                            "action_taken": codex_res.action_taken,
                            "matched_scripts": codex_res.matched_scripts,
                            "passed": execution_result.passed,
                            "retries_used": retries_used,
                            "selectors_count": len(selectors),
                            "generated_code": generated_code,
                            "error": error_msg,
                        },
                        level="DEFAULT" if execution_result.passed else "ERROR",
                        status_message=error_msg,
                    )
                self.langfuse_tracker.score_job(
                    trace_id=getattr(root_span, "trace_id", None),
                    execution_result=execution_result,
                    retries_used=retries_used,
                )
            except Exception as exc:
                logger.exception("Job %s failed with error: %s", job_id, exc)
                self.repository.complete_job(
                    job_id,
                    status=JobStatus.FAILED,
                    generated_files=changed_files,
                    generated_code=generated_code,
                    selectors=selectors,
                    execution_result=execution_result,
                    token_usage=total_tokens,
                    retries_used=retries_used,
                    error=str(exc),
                )
                if root_span is not None:
                    try:
                        root_span.update(
                            output={"status": JobStatus.FAILED.value, "error": str(exc)},
                            level="ERROR",
                            status_message=str(exc),
                        )
                    except Exception:
                        pass
            finally:
                self.workspace_manager.cleanup_workspace(job_id)
                self.langfuse_tracker.flush()

    def _validate_traced_files(
        self,
        *,
        workspace_dir,
        before_snapshot,
        matched_scripts: list[str],
        attempt: int,
    ) -> tuple[list[GeneratedFileInfo], Optional[str], Dict[str, str]]:
        changed_files = self.workspace_manager.collect_generated_files(
            workspace_dir, before_snapshot
        )
        with self.langfuse_tracker.observe_step(
            "changed-file-policy-check",
            as_type="guardrail",
            input_data=[{"path": f.path, "change_type": f.change_type} for f in changed_files],
            metadata={"attempt": attempt},
        ) as guard_span:
            self.script_validator.validate_changed_files(changed_files)
            if guard_span is not None:
                guard_span.update(output={"passed": True, "files_checked": len(changed_files)})

        generated_code = self._select_primary_code(changed_files, matched_scripts)
        selectors = self._safe_extract_selectors(generated_code)
        return changed_files, generated_code, selectors

    def _run_traced_tests(
        self,
        *,
        workspace_dir,
        command: Optional[str],
        framework: str,
        base_url: Optional[str],
        attempt: int,
    ) -> ExecutionResult:
        with self.langfuse_tracker.observe_step(
            f"{framework}-test-validation",
            as_type="evaluator",
            input_data={"command": command, "framework": framework, "attempt": attempt},
            metadata={"attempt": attempt},
        ) as eval_span:
            result = self.script_validator.run_tests(
                repo_dir=workspace_dir,
                command=command,
                framework=framework,
                base_url=base_url,
            )
            if eval_span is not None:
                eval_span.update(
                    output={
                        "passed": result.passed,
                        "exit_code": result.exit_code,
                        "command": result.command,
                        "total_tests": result.total_tests,
                        "passed_tests": result.passed_tests,
                        "failed_tests": result.failed_tests,
                        "duration_seconds": result.duration_seconds,
                        "output_summary": result.output_summary[:2000] if result.output_summary else "",
                    },
                    level="DEFAULT" if result.passed else "WARNING",
                    status_message=None if result.passed else f"exit_code={result.exit_code}",
                )
            return result

    def _select_primary_code(
        self,
        files: list[GeneratedFileInfo],
        matched_scripts: list[str],
    ) -> Optional[str]:
        by_path = {item.path: item.content for item in files if item.content}
        for path in matched_scripts:
            if path in by_path:
                return by_path[path]
        for item in files:
            if item.content and item.change_type != "deleted":
                return item.content
        return None

    def _build_request_batches(self, request: JobCreateRequest) -> List[JobCreateRequest]:
        """Split a single-requirement step list into incremental chunks when configured."""
        batch_size = self.settings.step_batch_size
        if batch_size <= 0 or len(request.test_requirements) != 1:
            return [request]

        req = request.test_requirements[0]
        if not isinstance(req, TestRequirement) or len(req.steps) <= batch_size:
            return [request]

        chunks = [
            req.steps[start : start + batch_size]
            for start in range(0, len(req.steps), batch_size)
        ]
        total = len(chunks)
        batches: List[JobCreateRequest] = []
        for idx, step_chunk in enumerate(chunks, start=1):
            is_last = idx == total
            chunk_req = req.model_copy(
                update={
                    "steps": step_chunk,
                    "expected_result": (
                        req.expected_result
                        if is_last
                        else f"All steps in batch {idx}/{total} pass cleanly."
                    ),
                }
            )
            batches.append(request.model_copy(update={"test_requirements": [chunk_req]}))
        return batches

    @staticmethod
    def _summarize_failure_line(attempt: int, output_summary: Optional[str]) -> str:
        """Build a concise 1-line summary of a failed attempt for retry history."""
        if not output_summary:
            return f"Attempt {attempt}: test failed (no output)."
        lines = [line.strip() for line in output_summary.splitlines() if line.strip()]
        error_line = next(
            (line for line in lines if line.startswith(("Error:", "Test timeout"))),
            lines[0],
        )
        locator_line = next(
            (line for line in lines if line.startswith(("Locator:", "- waiting for "))),
            None,
        )
        parts = [error_line]
        if locator_line and locator_line not in error_line:
            parts.append(locator_line.lstrip("- ").strip())
        summary = " | ".join(parts)
        if len(summary) > 280:
            summary = summary[:277].rstrip() + "..."
        return f"Attempt {attempt}: {summary}"

    def _safe_extract_selectors(self, code: Optional[str]) -> Dict[str, str]:
        if not code:
            return {}
        extracted = self.script_validator.extract_selectors_map(code)
        return extracted if isinstance(extracted, dict) else {}
