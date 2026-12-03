import os
import re
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

from app.api.schemas import GeneratedFileInfo, GitResult
from app.config import Settings


class GitValidationError(ValueError):
    """Raised when repository URL or branch fails security validation."""


class GitOperationError(RuntimeError):
    """Raised when a Git subprocess operation fails."""


_BRANCH_PATTERN = re.compile(r"^[A-Za-z0-9._/\-]+$")


class GitManager:
    """Handles repository allowlisting, isolated workspace cloning, and Python-controlled Git commit/push."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def validate_repository(self, repo_url: str) -> None:
        allowed = self.settings.allowed_repo_list
        if allowed:
            if not any(repo_url == item or repo_url.startswith(item) for item in allowed):
                raise GitValidationError(
                    f"Repository '{repo_url}' is not in the configured ALLOWED_REPOS allowlist"
                )
        if not (
            repo_url.startswith("https://")
            or repo_url.startswith("http://")
            or repo_url.startswith("ssh://")
            or repo_url.startswith("git@")
            or repo_url.startswith("file://")
        ):
            raise GitValidationError(f"Unsupported repository URL scheme: '{repo_url}'")

    def validate_branch(self, branch: str) -> None:
        if (
            not branch
            or branch.startswith("-")
            or ".." in branch
            or not _BRANCH_PATTERN.match(branch)
        ):
            raise GitValidationError(f"Invalid Git branch name: '{branch}'")

        prefixes = self.settings.authorized_branch_prefix_list
        if prefixes and not any(branch.startswith(prefix) for prefix in prefixes):
            raise GitValidationError(
                f"Branch '{branch}' is not authorized by AUTHORIZED_BRANCH_PREFIXES"
            )

    def prepare_workspace(self, job_id: str, repo_url: str, branch: str) -> Path:
        self.validate_repository(repo_url)
        self.validate_branch(branch)

        job_dir = self.settings.workspace_root.resolve() / job_id
        repo_dir = job_dir / "repo"
        if job_dir.exists():
            shutil.rmtree(job_dir)
        job_dir.mkdir(parents=True, exist_ok=True)

        self._run_git(
            ["clone", "--branch", branch, "--single-branch", repo_url, str(repo_dir)],
            cwd=job_dir,
        )
        return repo_dir

    def get_changed_files(self, repo_dir: Path) -> List[GeneratedFileInfo]:
        output = self._run_git(["status", "--porcelain"], cwd=repo_dir)
        files: List[GeneratedFileInfo] = []
        for line in output.splitlines():
            if not line.strip():
                continue
            status_code = line[:2]
            raw_path = line[3:].strip()
            if " -> " in raw_path:
                raw_path = raw_path.split(" -> ", 1)[1].strip()
            raw_path = raw_path.strip('"')

            if "?" in status_code or "A" in status_code:
                change_type = "created"
            elif "D" in status_code:
                change_type = "deleted"
            else:
                change_type = "modified"

            files.append(GeneratedFileInfo(path=raw_path, change_type=change_type))
        return files

    def commit_and_push(
        self,
        repo_dir: Path,
        branch: str,
        commit_message: str,
        files: List[GeneratedFileInfo],
    ) -> GitResult:
        if not files:
            return GitResult(commit_id=None, push_status="skipped_no_changes", branch=branch)

        self._run_git(["config", "user.name", self.settings.git_author_name], cwd=repo_dir)
        self._run_git(["config", "user.email", self.settings.git_author_email], cwd=repo_dir)

        paths = [f.path for f in files]
        self._run_git(["add", "--", *paths], cwd=repo_dir)
        self._run_git(["commit", "-m", commit_message], cwd=repo_dir)
        commit_id = self._run_git(["rev-parse", "HEAD"], cwd=repo_dir).strip()

        try:
            self._run_git(["push", "origin", branch], cwd=repo_dir)
            return GitResult(commit_id=commit_id, push_status="pushed", branch=branch)
        except GitOperationError:
            return GitResult(commit_id=commit_id, push_status="failed", branch=branch)

    def cleanup_workspace(self, job_id: str) -> None:
        if not self.settings.cleanup_workspace:
            return
        job_dir = self.settings.workspace_root.resolve() / job_id
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)

    def _run_git(self, args: List[str], cwd: Path) -> str:
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        askpass_path: Optional[Path] = None

        try:
            if self.settings.git_token and self.settings.git_token.get_secret_value():
                askpass_path = self._create_askpass_script(
                    self.settings.git_token.get_secret_value()
                )
                env["GIT_ASKPASS"] = str(askpass_path)

            result = subprocess.run(
                ["git", *args],
                cwd=str(cwd),
                env=env,
                capture_output=True,
                text=True,
                timeout=self.settings.execution_timeout_seconds,
                check=False,
            )
            if result.returncode != 0:
                stderr = self._redact_secret(result.stderr.strip())
                raise GitOperationError(
                    f"Git command failed ({' '.join(args[:2])}): {stderr or result.stdout.strip()}"
                )
            return result.stdout
        except subprocess.TimeoutExpired as exc:
            raise GitOperationError(f"Git command timed out: {' '.join(args[:2])}") from exc
        finally:
            if askpass_path and askpass_path.exists():
                askpass_path.unlink(missing_ok=True)

    def _create_askpass_script(self, token: str) -> Path:
        fd, path_str = tempfile.mkstemp(prefix="git_askpass_", suffix=".sh")
        path = Path(path_str)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("#!/bin/sh\n")
            handle.write('case "$1" in\n')
            handle.write('  *Username*) echo "x-access-token" ;;\n')
            handle.write(f'  *) echo "{token}" ;;\n')
            handle.write("esac\n")
        path.chmod(stat.S_IRWXU)
        return path

    def _redact_secret(self, text: str) -> str:
        if self.settings.git_token:
            secret = self.settings.git_token.get_secret_value()
            if secret:
                return text.replace(secret, "***")
        return text

