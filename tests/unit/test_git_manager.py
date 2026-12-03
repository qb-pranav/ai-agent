from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.api.schemas import GeneratedFileInfo
from app.config import Settings
from app.services.git_manager import GitManager, GitValidationError


def test_validate_repository_and_branch_allowlists(test_settings: Settings) -> None:
    manager = GitManager(test_settings)
    manager.validate_repository("https://github.com/org/sample-automation.git")
    manager.validate_branch("qa/new-tests")

    with pytest.raises(GitValidationError, match="ALLOWED_REPOS"):
        manager.validate_repository("https://github.com/other/repo.git")

    with pytest.raises(GitValidationError, match="AUTHORIZED_BRANCH_PREFIXES"):
        manager.validate_branch("main")


def test_get_changed_files_parses_porcelain_status(test_settings: Settings, tmp_path: Path) -> None:
    manager = GitManager(test_settings)
    porcelain = "\n".join(
        [
            "?? tests/logout.spec.ts",
            " M src/pages/InventoryPage.ts",
            " D tests/old.spec.ts",
        ]
    )

    with patch.object(manager, "_run_git", return_value=porcelain):
        files = manager.get_changed_files(tmp_path)

    assert files == [
        GeneratedFileInfo(path="tests/logout.spec.ts", change_type="created"),
        GeneratedFileInfo(path="src/pages/InventoryPage.ts", change_type="modified"),
        GeneratedFileInfo(path="tests/old.spec.ts", change_type="deleted"),
    ]


def test_commit_and_push_executes_git_commands(test_settings: Settings, tmp_path: Path) -> None:
    manager = GitManager(test_settings)
    files = [GeneratedFileInfo(path="tests/logout.spec.ts", change_type="created")]

    def fake_run_git(args: list[str], cwd: Path) -> str:
        if args[:2] == ["rev-parse", "HEAD"]:
            return "abc123def456\n"
        return ""

    with patch.object(manager, "_run_git", side_effect=fake_run_git) as run_mock:
        result = manager.commit_and_push(
            repo_dir=tmp_path,
            branch="qa/checkout-tests",
            commit_message="chore(qa): add logout test",
            files=files,
        )

    assert result.commit_id == "abc123def456"
    assert result.push_status == "pushed"
    assert result.branch == "qa/checkout-tests"
    called_cmds = [call.args[0] for call in run_mock.call_args_list]
    assert ["add", "--", "tests/logout.spec.ts"] in called_cmds
    assert ["push", "origin", "qa/checkout-tests"] in called_cmds


def test_commit_and_push_skips_when_no_files(test_settings: Settings, tmp_path: Path) -> None:
    manager = GitManager(test_settings)
    result = manager.commit_and_push(
        repo_dir=tmp_path,
        branch="qa/checkout-tests",
        commit_message="no-op",
        files=[],
    )
    assert result.commit_id is None
    assert result.push_status == "skipped_no_changes"

