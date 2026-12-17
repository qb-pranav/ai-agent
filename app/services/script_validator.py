import json
import logging
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.api.schemas import ExecutionResult, GeneratedFileInfo
from app.config import Settings

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://[^\s\"'<>`]+")
_QUOTED_TEXT_RE = re.compile(r"""(['"])((?:\\.|(?!\1).){2,80})\1""")
_ARIA_REF_RE = re.compile(r"\s*\[ref=[^\]]+\]")
_IGNORED_KEYWORDS = frozenset(
    {"chromium", "firefox", "webkit", "domcontentloaded", "networkidle", "load"}
)
_LOCATOR_EXPR_RE = re.compile(
    r"(?:getBy(?:Role|Label|Placeholder|Text|TestId|Title|AltText)|"
    r"get_by_(?:role|label|placeholder|text|test_id|title|alt_text)|"
    r"locator|waitForSelector|wait_for_selector)\([^)\n]*\)"
)

_ARIA_PROBE_SCRIPT = """
const targetUrl = process.argv[1];
const maxChars = Number(process.argv[2] || 3500);
(async () => {
  let pw;
  try { pw = require('playwright'); } catch { pw = require('@playwright/test'); }
  const browser = await pw.chromium.launch({
    headless: true,
    args: ['--no-sandbox', '--disable-dev-shm-usage']
  });
  try {
    const page = await browser.newPage();
    await page.goto(targetUrl, { waitUntil: 'domcontentloaded', timeout: 12000 });
    await page.waitForLoadState('networkidle', { timeout: 3000 }).catch(() => {});
    const body = page.locator('body');
    let out = '';
    if (typeof body.ariaSnapshot === 'function') {
      out = await body.ariaSnapshot();
    }
    if (!out) {
      out = await page.evaluate(() => {
        const items = [];
        const els = document.querySelectorAll('a,button,input,select,textarea,[role],h1,h2,h3');
        for (const el of els) {
          if (el.offsetParent === null && el.tagName !== 'BODY') continue;
          const tag = el.tagName.toLowerCase();
          const role = el.getAttribute('role') || tag;
          const name = (
            el.getAttribute('aria-label') ||
            el.getAttribute('placeholder') ||
            el.innerText ||
            el.getAttribute('name') ||
            ''
          ).trim().replace(/\\s+/g, ' ').slice(0, 80);
          if (name) items.push(`- ${role} "${name}"`);
        }
        return items.join('\\n');
      });
    }
    process.stdout.write(String(out || '').slice(0, maxChars));
  } finally {
    await browser.close();
  }
})().catch((err) => {
  process.stderr.write(String((err && err.message) || err));
  process.exit(1);
});
""".strip()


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

    def capture_failure_aria_snapshot(
        self,
        repo_dir: Path,
        execution_result: ExecutionResult,
        base_url: Optional[str] = None,
    ) -> Optional[str]:
        """Capture a compact ARIA snapshot after a failed test run."""
        if not self.settings.capture_aria_snapshot_on_failure:
            return None

        keywords = self._extract_failure_keywords(execution_result.output_summary)
        from_artifact = self._read_playwright_error_context(repo_dir)
        if from_artifact:
            cleaned = self._extract_snapshot_body(from_artifact)
            return self._truncate_snapshot(cleaned, keywords=keywords)

        target_url = self._resolve_failure_url(execution_result.output_summary, base_url)
        if not target_url:
            return None

        probed = self._probe_live_aria_snapshot(repo_dir, target_url)
        return self._truncate_snapshot(probed, keywords=keywords) if probed else None

    def _read_playwright_error_context(self, repo_dir: Path) -> Optional[str]:
        candidates: List[Path] = []
        report_path = repo_dir / "reports" / "json" / "results.json"
        if report_path.exists():
            try:
                data = json.loads(report_path.read_text(encoding="utf-8"))
                candidates.extend(self._collect_error_context_paths(data, repo_dir))
            except (OSError, json.JSONDecodeError):
                pass

        test_results_dir = repo_dir / "test-results"
        if test_results_dir.exists():
            candidates.extend(sorted(test_results_dir.rglob("error-context.md")))

        seen: set[Path] = set()
        for path in candidates:
            resolved = path.resolve()
            if resolved in seen or not resolved.is_file():
                continue
            seen.add(resolved)
            try:
                content = resolved.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if content:
                return content
        return None

    def _collect_error_context_paths(self, node: Any, repo_dir: Path) -> List[Path]:
        paths: List[Path] = []
        if isinstance(node, dict):
            if node.get("name") == "error-context" and isinstance(node.get("path"), str):
                raw_path = Path(node["path"])
                paths.append(raw_path if raw_path.is_absolute() else repo_dir / raw_path)
            for value in node.values():
                paths.extend(self._collect_error_context_paths(value, repo_dir))
        elif isinstance(node, list):
            for item in node:
                paths.extend(self._collect_error_context_paths(item, repo_dir))
        return paths

    def _resolve_failure_url(
        self,
        output_summary: str,
        base_url: Optional[str],
    ) -> Optional[str]:
        candidates = [
            match.rstrip(".,;:)]")
            for match in _URL_RE.findall(output_summary or "")
        ]
        if base_url:
            base_prefix = base_url.rstrip("/")
            for url in candidates:
                if url.startswith(base_prefix):
                    return url
        for url in candidates:
            if "playwright.dev" not in url:
                return url
        return base_url

    def _probe_live_aria_snapshot(self, repo_dir: Path, target_url: str) -> Optional[str]:
        if not (
            (repo_dir / "node_modules" / "playwright").exists()
            or (repo_dir / "node_modules" / "@playwright" / "test").exists()
        ):
            return None

        try:
            proc = subprocess.run(
                [
                    "node",
                    "-e",
                    _ARIA_PROBE_SCRIPT,
                    target_url,
                    str(self.settings.aria_snapshot_max_chars),
                ],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                timeout=self.settings.aria_snapshot_timeout_seconds,
                check=False,
            )
            if proc.returncode != 0:
                logger.debug("ARIA snapshot probe failed: %s", proc.stderr.strip()[:300])
                return None
            output = proc.stdout.strip()
            return output or None
        except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
            logger.debug("ARIA snapshot probe unavailable: %s", exc)
            return None

    def _extract_failure_keywords(self, output_summary: str) -> List[str]:
        """Extract human-readable target labels/text from Playwright error output."""
        if not output_summary:
            return []

        keywords: List[str] = []
        seen: set[str] = set()
        # Focus on the Call log / Error section when present to avoid noise from paths.
        for _, raw in _QUOTED_TEXT_RE.findall(output_summary):
            candidate = raw.strip()
            lower = candidate.lower()
            if (
                not candidate
                or lower in _IGNORED_KEYWORDS
                or "/" in candidate
                or "\\" in candidate
                or candidate.startswith((".", "#", "["))
                or not any(ch.isalpha() for ch in candidate)
            ):
                continue
            if lower not in seen:
                seen.add(lower)
                keywords.append(candidate)

        keywords.sort(key=len, reverse=True)
        return keywords[:8]

    def _extract_snapshot_body(self, raw: str) -> str:
        """Extract the `# Page snapshot` YAML ARIA tree from Playwright error-context.md."""
        # Playwright error-context.md puts `# Error details` in an unlabeled fence
        # before `# Page snapshot` (```yaml ... ```); prefer the YAML/Page snapshot fence.
        section = raw.split("# Page snapshot", 1)[1] if "# Page snapshot" in raw else raw
        yaml_blocks = re.findall(
            r"```ya?ml\s*\n(.*?)\n```",
            section,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if yaml_blocks:
            body = yaml_blocks[-1]
        else:
            any_blocks = re.findall(r"```\s*\n(.*?)\n```", section, flags=re.DOTALL)
            body = any_blocks[-1] if any_blocks else section
        body = _ARIA_REF_RE.sub("", body)
        return body.strip()

    def _truncate_snapshot(
        self,
        text: str,
        keywords: Optional[List[str]] = None,
    ) -> str:
        cleaned = _ARIA_REF_RE.sub("", text)
        compact = re.sub(r"\n{3,}", "\n\n", cleaned.strip())
        limit = self.settings.aria_snapshot_max_chars
        if len(compact) <= limit:
            return compact

        lines = compact.splitlines()
        anchor_idx = self._find_anchor_line(lines, keywords or [])
        if anchor_idx is not None:
            return self._slice_window_around(lines, anchor_idx, limit)

        return compact[:limit].rstrip() + "\n... [truncated]"

    def _find_anchor_line(self, lines: List[str], keywords: List[str]) -> Optional[int]:
        for kw in keywords:
            kw_lower = kw.lower()
            for idx, line in enumerate(lines):
                if kw_lower in line.lower():
                    return idx
        for idx, line in enumerate(lines):
            stripped = line.lstrip()
            if stripped.startswith(("- main", "main:")):
                return idx
        return None

    def _slice_window_around(self, lines: List[str], anchor_idx: int, limit: int) -> str:
        marker_overhead = 40 if limit > 120 else 0
        budget = limit - marker_overhead
        start = anchor_idx
        end = anchor_idx + 1
        current_len = len(lines[anchor_idx])

        while start > 0 or end < len(lines):
            progressed = False
            if start > 0:
                prev_len = len(lines[start - 1]) + 1
                if current_len + prev_len <= budget:
                    start -= 1
                    current_len += prev_len
                    progressed = True
            if end < len(lines):
                next_len = len(lines[end]) + 1
                if current_len + next_len <= budget:
                    current_len += next_len
                    end += 1
                    progressed = True
            if not progressed:
                break

        window = "\n".join(lines[start:end]).rstrip()
        if start > 0:
            window = "... [truncated above]\n" + window
        if end < len(lines):
            window = window + "\n... [truncated]"
        return window[:limit] if len(window) > limit else window

    def extract_selectors_map(self, code: Optional[str]) -> Dict[str, str]:
        """Extract Playwright locator expressions keyed by line number."""
        if not code:
            return {}
        selectors: Dict[str, str] = {}
        for line_no, line in enumerate(code.splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith(("//", "#")):
                continue
            matches = _LOCATOR_EXPR_RE.findall(stripped)
            if matches:
                selectors[f"line_{line_no}"] = " | ".join(matches)
        return selectors

    def _default_command(self, framework: str) -> str:
        lower = framework.lower()
        if lower in {"python", "pytest", "pytest-playwright"}:
            return "pytest"
        if lower == "playwright":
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
