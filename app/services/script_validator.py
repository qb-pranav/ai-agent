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


_FAILURE_DOM_RUNNER_STEM = "_ai_failure_dom_runner"
_FAILURE_DOM_FILENAME = "failure-dom.html"
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.DOTALL)
_VUE_SCOPE_ATTR_RE = re.compile(r'\s+data-v-[a-zA-Z0-9_-]+(?:="[^"]*")?')
_INLINE_STYLE_ATTR_RE = re.compile(r'\s+style="[^"]*"', flags=re.IGNORECASE)
_XMLNS_ATTR_RE = re.compile(r'\s+xmlns(?::[a-zA-Z0-9_-]+)?="[^"]*"', flags=re.IGNORECASE)


def _build_failure_dom_runner(target_rel: str, out_path: str) -> str:
    return (
        "const fs = require('fs');\n"
        "const path = require('path');\n"
        "const { test } = require('@playwright/test');\n"
        "test.afterEach(async ({ page }, testInfo) => {\n"
        "  if (testInfo.status === testInfo.expectedStatus) return;\n"
        "  try {\n"
        "    const html = await page.evaluate(() => {\n"
        "      if (!document.body) return '';\n"
        "      const clone = document.body.cloneNode(true);\n"
        "      for (const el of clone.querySelectorAll('script, style, noscript, svg path')) {\n"
        "        el.remove();\n"
        "      }\n"
        "      return clone.innerHTML;\n"
        "    });\n"
        f"    const outPath = {json.dumps(out_path)};\n"
        "    fs.mkdirSync(path.dirname(outPath), { recursive: true });\n"
        "    fs.writeFileSync(outPath, html || '', 'utf8');\n"
        "  } catch (_) {}\n"
        "});\n"
        f"require({json.dumps(target_rel)});\n"
    )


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

        failure_dom_path = repo_dir / "reports" / _FAILURE_DOM_FILENAME
        if failure_dom_path.exists():
            try:
                failure_dom_path.unlink()
            except OSError:
                pass

        runner_path: Optional[Path] = None
        if framework == "playwright" and self.settings.capture_failure_dom_on_failure:
            cmd_parts, runner_path = self._maybe_wrap_playwright_runner(
                repo_dir, cmd_parts, failure_dom_path
            )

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
        finally:
            if runner_path is not None and runner_path.exists():
                try:
                    runner_path.unlink()
                except OSError:
                    pass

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

    def _maybe_wrap_playwright_runner(
        self,
        repo_dir: Path,
        cmd_parts: List[str],
        failure_dom_path: Path,
    ) -> tuple[List[str], Optional[Path]]:
        """Wrap a single Playwright JS/TS spec with an afterEach DOM HTML dumper."""
        spec_indices = [
            idx
            for idx, part in enumerate(cmd_parts)
            if not part.startswith("-")
            and part.endswith((".spec.js", ".test.js", ".spec.ts", ".test.ts"))
        ]
        if len(spec_indices) != 1:
            return cmd_parts, None

        idx = spec_indices[0]
        target_rel_arg = cmd_parts[idx]
        target_path = (repo_dir / target_rel_arg).resolve()
        try:
            target_path.relative_to(repo_dir.resolve())
        except ValueError:
            return cmd_parts, None
        if not target_path.is_file():
            return cmd_parts, None

        suffix = ".spec.ts" if target_rel_arg.endswith(".ts") else ".spec.js"
        tests_dir = repo_dir / "tests"
        runner_dir = tests_dir if tests_dir.is_dir() else target_path.parent
        runner_path = runner_dir / f"{_FAILURE_DOM_RUNNER_STEM}{suffix}"
        rel_import = os.path.relpath(target_path, runner_dir).replace("\\", "/")
        if not rel_import.startswith("."):
            rel_import = f"./{rel_import}"

        try:
            runner_path.write_text(
                _build_failure_dom_runner(rel_import, str(failure_dom_path.resolve())),
                encoding="utf-8",
            )
        except OSError:
            return cmd_parts, None

        wrapped = list(cmd_parts)
        wrapped[idx] = runner_path.relative_to(repo_dir).as_posix()
        return wrapped, runner_path

    def capture_failure_dom_snippet(
        self,
        repo_dir: Path,
        execution_result: ExecutionResult,
    ) -> Optional[str]:
        """Read and slice a compact authenticated HTML snippet captured at test failure."""
        if not self.settings.capture_failure_dom_on_failure:
            return None

        dom_path = repo_dir / "reports" / _FAILURE_DOM_FILENAME
        if not dom_path.is_file():
            return None
        try:
            raw_html = dom_path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return None
        if not raw_html:
            return None

        cleaned = _HTML_COMMENT_RE.sub("", raw_html)
        cleaned = _VUE_SCOPE_ATTR_RE.sub("", cleaned)
        cleaned = _INLINE_STYLE_ATTR_RE.sub("", cleaned)
        cleaned = _XMLNS_ATTR_RE.sub("", cleaned)
        cleaned = re.sub(r">\s+<", "><", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

        limit = self.settings.failure_dom_max_chars
        if len(cleaned) <= limit:
            return cleaned

        keywords = self._extract_failure_keywords(execution_result.output_summary)
        lowered = cleaned.lower()
        anchor: Optional[int] = None
        for kw in keywords:
            pos = lowered.find(kw.lower())
            if pos != -1:
                anchor = pos
                break
        if anchor is None:
            main_pos = lowered.find("<main")
            anchor = main_pos if main_pos != -1 else 0

        budget = limit - 40 if limit > 120 else limit
        start = max(0, anchor - int(budget * 0.4))
        end = min(len(cleaned), start + budget)
        if end - start < budget and start > 0:
            start = max(0, end - budget)

        # Snap boundaries to nearby tag edges when possible to keep markup readable.
        if start > 0:
            tag_open = cleaned.rfind("<", max(0, start - 80), start + 1)
            if tag_open != -1:
                start = tag_open
        if end < len(cleaned):
            tag_close = cleaned.find(">", end, min(len(cleaned), end + 80))
            if tag_close != -1:
                end = tag_close + 1

        snippet = cleaned[start:end].strip()
        if start > 0:
            snippet = "... " + snippet
        if end < len(cleaned):
            snippet = snippet + " ..."
        return snippet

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
