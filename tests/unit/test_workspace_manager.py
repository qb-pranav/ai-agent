from pathlib import Path
from unittest.mock import patch

from app.config import Settings
from app.services.workspace_manager import WorkspaceManager


def test_prepare_and_collect_javascript_workspace(test_settings: Settings) -> None:
    manager = WorkspaceManager(test_settings)
    with patch.object(manager, "_attach_shared_node_modules"):
        ws = manager.prepare_workspace("job-js", language="javascript")

    assert (ws / "package.json").exists()
    pw_cfg = (ws / "playwright.config.js").read_text(encoding="utf-8")
    assert "actionTimeout: 10000" in pw_cfg
    assert "navigationTimeout: 30000" in pw_cfg
    assert (ws / "tests").is_dir()

    before = manager.snapshot_files(ws)
    script_path = ws / "tests" / "login.spec.js"
    script_content = "const { test } = require('@playwright/test');\n"
    script_path.write_text(script_content, encoding="utf-8")

    # Ignored runtime outputs must not appear as generated files
    (ws / "reports" / "json").mkdir(parents=True)
    (ws / "reports" / "json" / "results.json").write_text("{}", encoding="utf-8")
    (ws / ".playwright-mcp").mkdir()
    (ws / ".playwright-mcp" / "page-snapshot.yml").write_text("- button \"Login\"\n", encoding="utf-8")
    (ws / ".playwright-mcp" / "screenshot.png").write_bytes(b"\x89PNG")

    generated = manager.collect_generated_files(ws, before)
    assert len(generated) == 1
    assert generated[0].path == "tests/login.spec.js"
    assert generated[0].change_type == "created"
    assert generated[0].content == script_content

    manager.cleanup_workspace("job-js")
    assert not ws.exists()


def test_prepare_python_workspace(test_settings: Settings) -> None:
    manager = WorkspaceManager(test_settings)
    ws = manager.prepare_workspace("job-py", language="python")

    assert (ws / "pytest.ini").exists()
    assert (ws / "tests").is_dir()
    assert not (ws / "package.json").exists()

