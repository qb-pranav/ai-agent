import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.api.schemas import GeneratedFileInfo
from app.config import Settings
from app.services.script_validator import ScriptValidator, SecurityValidationError


def test_validate_changed_files_blocks_restricted_paths_and_extensions(test_settings: Settings) -> None:
    validator = ScriptValidator(test_settings)
    validator.validate_changed_files(
        [GeneratedFileInfo(path="tests/auth.spec.ts", change_type="modified")]
    )

    with pytest.raises(SecurityValidationError, match="restricted path"):
        validator.validate_changed_files(
            [GeneratedFileInfo(path=".github/workflows/ci.yml", change_type="modified")]
        )

    with pytest.raises(SecurityValidationError, match="ALLOWED_MODIFICATION_EXTENSIONS"):
        validator.validate_changed_files(
            [GeneratedFileInfo(path="scripts/hack.sh", change_type="created")]
        )


def test_run_tests_parses_playwright_json_report(test_settings: Settings, tmp_path: Path) -> None:
    validator = ScriptValidator(test_settings)
    (tmp_path / "node_modules").mkdir()
    report_dir = tmp_path / "reports" / "json"
    report_dir.mkdir(parents=True)
    (report_dir / "results.json").write_text(
        json.dumps({"stats": {"expected": 5, "unexpected": 0, "skipped": 0, "flaky": 0}}),
        encoding="utf-8",
    )

    mock_proc = MagicMock(returncode=0, stdout="5 passed", stderr="")
    with patch("app.services.script_validator.subprocess.run", return_value=mock_proc):
        result = validator.run_tests(tmp_path, command="npx playwright test")

    assert result.passed is True
    assert result.exit_code == 0
    assert result.total_tests == 5
    assert result.passed_tests == 5
    assert result.failed_tests == 0

