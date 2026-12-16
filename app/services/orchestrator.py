import logging
from typing import Dict, Optional, Union

from app.api.schemas import (
    ExecutionResult,
    GeneratedFileInfo,
    JobCreateRequest,
    JobStatus,
    TokenUsage,
)
from app.config import Settings
from app.db.repository import JobRepository
from app.services.codex_adapter import CodexAdapter
from app.services.gemini_adapter import GeminiAdapter
from app.services.reporting import merge_token_usage
from app.services.script_validator import ScriptValidator
from app.services.workspace_manager import WorkspaceManager

logger = logging.getLogger(__name__)

AgentAdapter = Union[CodexAdapter, GeminiAdapter]


def build_agent_adapter(settings: Settings) -> AgentAdapter:
    if settings.agent_provider == "gemini":
        return GeminiAdapter(settings)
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
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.workspace_manager = workspace_manager or WorkspaceManager(settings)
        self.codex_adapter = codex_adapter or build_agent_adapter(settings)
        self.script_validator = script_validator or ScriptValidator(settings)

    def execute_job(self, job_id: str, request: JobCreateRequest) -> None:
        total_tokens = TokenUsage()
        retries_used = 0
        changed_files: list[GeneratedFileInfo] = []
        execution_result: Optional[ExecutionResult] = None
        generated_code: Optional[str] = None
        selectors: Dict[str, str] = {}

        try:
            workspace_dir = self.workspace_manager.prepare_workspace(
                job_id=job_id,
                language=request.target_language,
            )
            before_snapshot = self.workspace_manager.snapshot_files(workspace_dir)

            codex_res = self.codex_adapter.run_codex(workspace_dir, request)
            total_tokens = merge_token_usage(total_tokens, codex_res.token_usage)

            changed_files = self.workspace_manager.collect_generated_files(
                workspace_dir, before_snapshot
            )
            self.script_validator.validate_changed_files(changed_files)
            generated_code = self._select_primary_code(changed_files, codex_res.matched_scripts)
            selectors = self._safe_extract_selectors(generated_code)

            test_command = request.test_command or codex_res.test_command
            run_framework = "pytest" if request.target_language == "python" else request.framework
            base_url = request.base_url or (
                request.target_environment
                if request.target_environment and request.target_environment.startswith(("http://", "https://"))
                else None
            )

            execution_result = self.script_validator.run_tests(
                repo_dir=workspace_dir,
                command=test_command,
                framework=run_framework,
                base_url=base_url,
            )

            while not execution_result.passed and retries_used < self.settings.max_retries:
                retries_used += 1
                logger.info("Job %s retrying AI fix (%d/%d)", job_id, retries_used, self.settings.max_retries)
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
                if aria_snapshot:
                    execution_result.aria_snapshot = aria_snapshot

                codex_res = self.codex_adapter.run_codex(
                    workspace_dir,
                    request,
                    failure_context=execution_result.output_summary,
                    aria_snapshot=aria_snapshot,
                )
                total_tokens = merge_token_usage(total_tokens, codex_res.token_usage)

                changed_files = self.workspace_manager.collect_generated_files(
                    workspace_dir, before_snapshot
                )
                self.script_validator.validate_changed_files(changed_files)
                generated_code = self._select_primary_code(changed_files, codex_res.matched_scripts)
                selectors = self._safe_extract_selectors(generated_code)

                test_command = request.test_command or codex_res.test_command or test_command
                execution_result = self.script_validator.run_tests(
                    repo_dir=workspace_dir,
                    command=test_command,
                    framework=run_framework,
                    base_url=base_url,
                )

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
                metadata={"codex_summary": codex_res.summary},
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
        finally:
            self.workspace_manager.cleanup_workspace(job_id)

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

    def _safe_extract_selectors(self, code: Optional[str]) -> Dict[str, str]:
        if not code:
            return {}
        extracted = self.script_validator.extract_selectors_map(code)
        return extracted if isinstance(extracted, dict) else {}
