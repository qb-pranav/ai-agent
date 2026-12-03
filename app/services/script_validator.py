import json
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import List, Optional

from app.api.schemas import ExecutionResult, GeneratedFileInfo
from app.config import Settings


class SecurityValidationError(ValueError):
    """Raised when modified files violate repository path or extension policies."""


class ScriptValidator:
    """Validates modified files against security policies and executes test scripts."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def validate_changed_files(self, files: List[GeneratedFileInfo]) -> None:
        restricted_prefixes = self.settings.restricted_path_prefix_list
        allowed_extensions = self.settings.allowed_modification_extension_list

        for file_info in files:
            normalized = file_info.path.replace("\\", "/")
            while normalized.startswith("./"):
                normalized = normalized[2:]
            normalized = normalized.lstrip("/")
            if ".." in Path(normalized).parts:
                raise SecurityValidationError(
                    f"Path traversal detected in modified file: '{file_info.path}'"
                )

            for prefix in restricted_prefixes:
                if normalized.startswith(prefix) or f"/{prefix}" in normalized:
                    raise SecurityValidationError(
                        f"Modification of restricted path '{file_info.path}' is not permitted"
                    )

            if file_info.change_type != "deleted" and allowed_extensions:
                suffix = Path(normalized).suffix.lower()
                if suffix not in allowed_extensions:
                    raise SecurityValidationError(
                        f"File extension '{suffix}' for '{file_info.path}' is not in ALLOWED_MODIFICATION_EXTENSIONS"
                    )

    def ensure_dependencies(self, repo_dir: Path) -> None:
        package_json = repo_dir / "package.json"
        node_modules = repo_dir / "node_modules"
        if package_json.exists() and not node_modules.exists():
            install_cmd = ["npm", "ci"] if (repo_dir / "package-lock.json").exists() else ["npm", "install"]
            subprocess.run(
                install_cmd,
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                timeout=self.settings.execution_timeout_seconds,
                check=False,
            )

    def run_tests(
        self,
        repo_dir: Path,
        command: Optional[str] = None,
        framework: str = "playwright",
        base_url: Optional[str] = None,
    ) -> ExecutionResult:
        self.ensure_dependencies(repo_dir)

        resolved_command = (command or self._default_command(framework)).strip()
        cmd_parts = shlex.split(resolved_command)

        env = os.environ.copy()
        if base_url:
            env["BASE_URL"] = base_url

        start = time.monotonic()
        try:
            proc = subprocess.run(
                cmd_parts,
                cwd=str(repo_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=self.settings.execution_timeout_seconds,
                check=False,
            )
            duration = round(time.monotonic() - start, 3)
            combined_output = "\n".join(
                part for part in (proc.stdout.strip(), proc.stderr.strip()) if part
            )
            counts = self._parse_playwright_json_report(repo_dir)
            return ExecutionResult(
                passed=proc.returncode == 0,
                exit_code=proc.returncode,
                command=resolved_command,
                total_tests=counts["total"],
                passed_tests=counts["passed"],
                failed_tests=counts["failed"],
                skipped_tests=counts["skipped"],
                duration_seconds=duration,
                output_summary=combined_output[-4000:],
            )
        except subprocess.TimeoutExpired:
            duration = round(time.monotonic() - start, 3)
            return ExecutionResult(
                passed=False,
                exit_code=124,
                command=resolved_command,
                duration_seconds=duration,
                output_summary=f"Test execution timed out after {self.settings.execution_timeout_seconds}s",
            )

    def _default_command(self, framework: str) -> str:
        if framework.lower() == "playwright":
            return "npx playwright test"
        return "npm test"

    def _parse_playwright_json_report(self, repo_dir: Path) -> dict[str, int]:
        report_path = repo_dir / "reports" / "json" / "results.json"
        if not report_path.exists():
            return {"total": 0, "passed": 0, "failed": 0, "skipped": 0}
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
            stats = data.get("stats") or {}
            expected = int(stats.get("expected", 0) or 0)
            unexpected = int(stats.get("unexpected", 0) or 0)
            skipped = int(stats.get("skipped", 0) or 0)
            flaky = int(stats.get("flaky", 0) or 0)
            total = expected + unexpected + skipped + flaky
            return {
                "total": total,
                "passed": expected + flaky,
                "failed": unexpected,
                "skipped": skipped,
            }
        except (OSError, json.JSONDecodeError, ValueError):
            return {"total": 0, "passed": 0, "failed": 0, "skipped": 0}
