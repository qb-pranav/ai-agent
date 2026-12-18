import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.api.schemas import ExecutionResult, GeneratedFileInfo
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


def test_capture_failure_aria_snapshot_reads_and_truncates_error_context(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    limited_settings = test_settings.model_copy(update={"aria_snapshot_max_chars": 500})
    validator = ScriptValidator(limited_settings)

    error_ctx_dir = tmp_path / "test-results" / "login-chromium"
    error_ctx_dir.mkdir(parents=True)
    long_snapshot = "- heading \"Login\"\n" + ("- button \"Submit\"\n" * 60)
    (error_ctx_dir / "error-context.md").write_text(long_snapshot, encoding="utf-8")

    failed_result = ExecutionResult(
        passed=False,
        exit_code=1,
        command="npx playwright test",
        output_summary="Locator timeout",
    )
    captured = validator.capture_failure_aria_snapshot(tmp_path, failed_result)

    assert captured is not None
    assert captured.startswith('- heading "Login"')
    assert captured.endswith("... [truncated]")
    assert len(captured) <= 520


def test_capture_failure_aria_snapshot_probes_url_when_no_error_context(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    validator = ScriptValidator(test_settings)
    (tmp_path / "node_modules" / "@playwright" / "test").mkdir(parents=True)

    failed_result = ExecutionResult(
        passed=False,
        exit_code=1,
        command="npx playwright test",
        output_summary='Timed out waiting for locator on https://example.com/dashboard',
    )
    mock_proc = MagicMock(
        returncode=0,
        stdout='- link "PIM"\n- heading "Dashboard"\n',
        stderr="",
    )
    with patch("app.services.script_validator.subprocess.run", return_value=mock_proc) as run_mock:
        captured = validator.capture_failure_aria_snapshot(
            tmp_path,
            failed_result,
            base_url="https://example.com",
        )

    assert captured == '- link "PIM"\n- heading "Dashboard"'
    cmd = run_mock.call_args[0][0]
    assert cmd[0] == "node"
    assert cmd[3] == "https://example.com/dashboard"


def test_capture_failure_aria_snapshot_returns_none_when_disabled(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    disabled_settings = test_settings.model_copy(
        update={"capture_aria_snapshot_on_failure": False}
    )
    validator = ScriptValidator(disabled_settings)
    error_ctx_dir = tmp_path / "test-results"
    error_ctx_dir.mkdir()
    (error_ctx_dir / "error-context.md").write_text('- button "Login"', encoding="utf-8")

    failed_result = ExecutionResult(
        passed=False,
        exit_code=1,
        command="npx playwright test",
        output_summary="Failed",
    )
    assert validator.capture_failure_aria_snapshot(tmp_path, failed_result) is None


def test_extract_selectors_map_extracts_playwright_locators(test_settings: Settings) -> None:
    validator = ScriptValidator(test_settings)
    code = (
        "const { test } = require('@playwright/test');\n"
        "// await page.locator('#ignored-comment').click();\n"
        "await page.getByRole('textbox', { name: 'Username' }).fill('Admin');\n"
        "await page.getByRole('button', { name: 'Login' }).click();\n"
    )
    selectors = validator.extract_selectors_map(code)
    assert selectors == {
        "line_3": "getByRole('textbox', { name: 'Username' })",
        "line_4": "getByRole('button', { name: 'Login' })",
    }


def test_capture_failure_aria_snapshot_centers_around_failing_keyword_and_strips_refs(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    limited_settings = test_settings.model_copy(update={"aria_snapshot_max_chars": 500})
    validator = ScriptValidator(limited_settings)

    nav_lines = "\n".join(f'  - link "Nav Item {i}" [ref=e{i}]' for i in range(45))
    error_ctx_dir = tmp_path / "test-results" / "test-run"
    error_ctx_dir.mkdir(parents=True)
    (error_ctx_dir / "error-context.md").write_text(
        (
            "# Page snapshot\n\n"
            "```yaml\n"
            "- navigation [ref=e1]:\n"
            f"{nav_lines}\n"
            "- main [ref=e100]:\n"
            '  - heading "Leave List" [ref=e101]\n'
            '  - generic [ref=e102]:\n'
            '    - text: Include Past Employees\n'
            '    - checkbox [ref=e103]\n'
            '  - button "Search" [ref=e104]\n'
            "```\n"
        ),
        encoding="utf-8",
    )

    failed_result = ExecutionResult(
        passed=False,
        exit_code=1,
        command="npx playwright test",
        output_summary="waiting for locator('.oxd-input-group').filter({ hasText: 'Include Past Employees' })",
    )
    captured = validator.capture_failure_aria_snapshot(tmp_path, failed_result)

    assert captured is not None
    assert len(captured) <= 500
    assert "[ref=" not in captured
    assert "# Page snapshot" not in captured
    assert "Include Past Employees" in captured
    assert "- checkbox" in captured
    assert "... [truncated above]" in captured


def test_capture_failure_aria_snapshot_falls_back_to_main_landmark(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    limited_settings = test_settings.model_copy(update={"aria_snapshot_max_chars": 500})
    validator = ScriptValidator(limited_settings)

    nav_lines = "\n".join(f'  - link "Menu {i}"' for i in range(40))
    error_ctx_dir = tmp_path / "test-results" / "test-run"
    error_ctx_dir.mkdir(parents=True)
    (error_ctx_dir / "error-context.md").write_text(
        (
            "- navigation:\n"
            f"{nav_lines}\n"
            "- main:\n"
            '  - heading "Checkout Overview"\n'
            '  - button "Place Order"\n'
        ),
        encoding="utf-8",
    )

    failed_result = ExecutionResult(
        passed=False,
        exit_code=1,
        command="npx playwright test",
        output_summary="Test timeout exceeded",
    )
    captured = validator.capture_failure_aria_snapshot(tmp_path, failed_result)

    assert captured is not None
    assert len(captured) <= 500
    assert 'heading "Checkout Overview"' in captured
    assert 'button "Place Order"' in captured


def test_capture_failure_aria_snapshot_skips_error_details_fence_for_page_snapshot_yaml(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    validator = ScriptValidator(test_settings)
    error_ctx_dir = tmp_path / "test-results" / "test-run"
    error_ctx_dir.mkdir(parents=True)
    (error_ctx_dir / "error-context.md").write_text(
        (
            "# Test info\n\n"
            "- Name: TC-OHRM-021\n\n"
            "# Error details\n\n"
            "```\n"
            "Error: locator.check: Test timeout of 60000ms exceeded.\n"
            "```\n\n"
            "# Page snapshot\n\n"
            "```yaml\n"
            "- main [ref=e10]:\n"
            '  - heading "Leave List" [ref=e11]\n'
            '  - text: Include Past Employees\n'
            '  - checkbox [ref=e12]\n'
            "```\n"
        ),
        encoding="utf-8",
    )

    failed_result = ExecutionResult(
        passed=False,
        exit_code=1,
        command="npx playwright test",
        output_summary="waiting for locator('.oxd-input-group').filter({ hasText: 'Include Past Employees' })",
    )
    captured = validator.capture_failure_aria_snapshot(tmp_path, failed_result)

    assert captured is not None
    assert "Error: locator.check" not in captured
    assert 'heading "Leave List"' in captured
    assert "Include Past Employees" in captured
    assert "- checkbox" in captured


def test_run_tests_wraps_single_spec_for_failure_dom_and_cleans_up(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    validator = ScriptValidator(test_settings)
    (tmp_path / "node_modules").mkdir()
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "login.spec.js").write_text("// test\n", encoding="utf-8")

    seen_cmd: list[str] = []

    def fake_run(cmd, **kwargs):
        seen_cmd.extend(cmd)
        runner = tmp_path / cmd[-1]
        assert runner.is_file()
        assert "require(\"./login.spec.js\")" in runner.read_text(encoding="utf-8")
        return MagicMock(returncode=0, stdout="1 passed", stderr="")

    with patch("app.services.script_validator.subprocess.run", side_effect=fake_run):
        res = validator.run_tests(tmp_path, command="npx playwright test tests/login.spec.js")

    assert res.passed is True
    assert res.command == "npx playwright test tests/login.spec.js"
    assert seen_cmd[-1] == "tests/_ai_failure_dom_runner.spec.js"
    assert not (tests_dir / "_ai_failure_dom_runner.spec.js").exists()


def test_capture_failure_dom_snippet_cleans_and_centers_around_keyword(
    test_settings: Settings,
    tmp_path: Path,
) -> None:
    settings = test_settings.model_copy(update={"failure_dom_max_chars": 300})
    validator = ScriptValidator(settings)
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    html = (
        "<!-- comment -->"
        + ("<div data-v-123=\"\" style=\"color:red\">nav item</div>" * 20)
        + '<span data-v-ab12="" class="oxd-chip">Pending Approval<i data-v-ab12="" class="oxd-icon bi-x"></i></span>'
        + ("<div>footer</div>" * 20)
    )
    (reports_dir / "failure-dom.html").write_text(html, encoding="utf-8")

    failed = ExecutionResult(
        passed=False,
        exit_code=1,
        command="npx playwright test tests/login.spec.js",
        output_summary="waiting for getByText('Pending Approval').locator('i')",
    )
    snippet = validator.capture_failure_dom_snippet(tmp_path, failed)

    assert snippet is not None
    assert "data-v-" not in snippet
    assert "style=" not in snippet
    assert "<!--" not in snippet
    assert '<span class="oxd-chip">Pending Approval<i class="oxd-icon bi-x"></i></span>' in snippet

    disabled = ScriptValidator(test_settings.model_copy(update={"capture_failure_dom_on_failure": False}))
    assert disabled.capture_failure_dom_snippet(tmp_path, failed) is None

