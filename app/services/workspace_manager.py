import json
import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Dict, List, Tuple

from app.api.schemas import GeneratedFileInfo
from app.config import Settings

_IGNORED_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        "reports",
        "test-results",
        "playwright-report",
        ".playwright-mcp",
        ".pytest_cache",
        "__pycache__",
    }
)

_PACKAGE_JSON = {
    "name": "standalone-playwright-runner",
    "version": "1.0.0",
    "private": True,
    "scripts": {
        "test": "playwright test",
    },
    "devDependencies": {
        "@playwright/test": "^1.50.0",
    },
}

_PLAYWRIGHT_CONFIG_JS = """const { defineConfig, devices } = require('@playwright/test');

module.exports = defineConfig({
  testDir: './tests',
  fullyParallel: true,
  retries: 0,
  timeout: 60000,
  expect: {
    timeout: 10000,
  },
  reporter: [
    ['list'],
    ['json', { outputFile: 'reports/json/results.json' }],
  ],
  use: {
    baseURL: process.env.BASE_URL || undefined,
    headless: true,
    actionTimeout: 10000,
    navigationTimeout: 30000,
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
    video: 'off',
  },
  projects: [
    {
      name: 'chromium',
      use: {
        ...devices['Desktop Chrome'],
        launchOptions: {
          args: ['--no-sandbox', '--disable-dev-shm-usage'],
        },
      },
    },
  ],
});
"""

_TSCONFIG_JSON = {
    "compilerOptions": {
        "target": "ES2022",
        "module": "commonjs",
        "moduleResolution": "node",
        "strict": False,
        "esModuleInterop": True,
        "skipLibCheck": True,
    },
    "include": ["tests/**/*.ts", "playwright.config.js"],
}

_PYTEST_INI = """[pytest]
testpaths = tests
"""


class WorkspaceManager:
    """Manages isolated per-job workspaces without Git cloning or pushing."""

    _cache_lock = threading.Lock()

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def prepare_workspace(self, job_id: str, language: str = "javascript") -> Path:
        root = self.settings.workspace_root.resolve()
        job_dir = root / job_id
        if job_dir.exists():
            shutil.rmtree(job_dir)
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "tests").mkdir(exist_ok=True)

        if language == "python":
            (job_dir / "pytest.ini").write_text(_PYTEST_INI, encoding="utf-8")
            return job_dir

        (job_dir / "package.json").write_text(
            json.dumps(_PACKAGE_JSON, indent=2) + "\n",
            encoding="utf-8",
        )
        (job_dir / "playwright.config.js").write_text(_PLAYWRIGHT_CONFIG_JS, encoding="utf-8")
        if language == "typescript":
            (job_dir / "tsconfig.json").write_text(
                json.dumps(_TSCONFIG_JSON, indent=2) + "\n",
                encoding="utf-8",
            )

        self._attach_shared_node_modules(root, job_dir)
        return job_dir

    def _attach_shared_node_modules(self, workspace_root: Path, job_dir: Path) -> None:
        cache_dir = workspace_root / "_shared_node_cache"
        cached_modules = cache_dir / "node_modules"

        with self._cache_lock:
            if not cached_modules.exists():
                cache_dir.mkdir(parents=True, exist_ok=True)
                (cache_dir / "package.json").write_text(
                    json.dumps(_PACKAGE_JSON, indent=2) + "\n",
                    encoding="utf-8",
                )
                try:
                    proc = subprocess.run(
                        ["npm", "install", "--no-audit", "--no-fund"],
                        cwd=str(cache_dir),
                        capture_output=True,
                        text=True,
                        timeout=self.settings.execution_timeout_seconds,
                        check=False,
                    )
                    if proc.returncode != 0:
                        return
                except (FileNotFoundError, subprocess.TimeoutExpired):
                    return

        target_link = job_dir / "node_modules"
        if cached_modules.exists() and not target_link.exists():
            os.symlink(cached_modules, target_link, target_is_directory=True)

    def snapshot_files(self, workspace_dir: Path) -> Dict[str, Tuple[int, int]]:
        snapshot: Dict[str, Tuple[int, int]] = {}
        for path in self._iter_workspace_files(workspace_dir):
            rel = path.relative_to(workspace_dir).as_posix()
            stat = path.stat()
            snapshot[rel] = (stat.st_mtime_ns, stat.st_size)
        return snapshot

    def collect_generated_files(
        self,
        workspace_dir: Path,
        before: Dict[str, Tuple[int, int]],
    ) -> List[GeneratedFileInfo]:
        files: List[GeneratedFileInfo] = []
        current_paths: set[str] = set()

        for path in sorted(self._iter_workspace_files(workspace_dir)):
            rel = path.relative_to(workspace_dir).as_posix()
            current_paths.add(rel)
            stat = path.stat()
            sig = (stat.st_mtime_ns, stat.st_size)

            if rel not in before:
                change_type = "created"
            elif before[rel] != sig:
                change_type = "modified"
            else:
                continue

            content = path.read_text(encoding="utf-8", errors="replace")
            files.append(
                GeneratedFileInfo(
                    path=rel,
                    change_type=change_type,
                    content=content,
                )
            )

        for rel in sorted(before):
            if rel not in current_paths:
                files.append(GeneratedFileInfo(path=rel, change_type="deleted"))

        return files

    def cleanup_workspace(self, job_id: str) -> None:
        if not self.settings.cleanup_workspace:
            return
        job_dir = self.settings.workspace_root.resolve() / job_id
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)

    def _iter_workspace_files(self, workspace_dir: Path) -> List[Path]:
        collected: List[Path] = []
        for root, dirs, filenames in os.walk(workspace_dir, followlinks=False):
            dirs[:] = [d for d in dirs if d not in _IGNORED_DIRS]
            root_path = Path(root)
            for name in filenames:
                if name.startswith("_ai_failure_dom_runner."):
                    continue
                collected.append(root_path / name)
        return collected

