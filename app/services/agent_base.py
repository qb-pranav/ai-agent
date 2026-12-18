import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.api.schemas import JobCreateRequest, TokenUsage


@dataclass
class CodexResponse:
    """Normalized response returned by CLI coding agent adapters."""

    action_taken: str
    matched_scripts: List[str]
    test_command: Optional[str]
    summary: str
    token_usage: TokenUsage
    raw_events_count: int
    prompt: Optional[str] = None


def build_scripting_prompt(
    request: JobCreateRequest,
    failure_context: Optional[str] = None,
    aria_snapshot: Optional[str] = None,
    use_playwright_mcp: bool = False,
    previous_failures: Optional[List[str]] = None,
    failure_dom_html: Optional[str] = None,
    verified_script: Optional[str] = None,
    batch_info: Optional[Tuple[int, int]] = None,
) -> str:
    """Build the standardized QA automation prompt shared across CLI agents."""
    requirements_json = json.dumps(
        [
            req.model_dump() if hasattr(req, "model_dump") else req
            for req in request.test_requirements
        ],
        indent=2,
    )
    base_url_line = f"Base URL: {request.base_url}\n" if request.base_url else ""

    language = request.target_language
    default_file = (
        "tests/test_generated.py"
        if language == "python"
        else "tests/generated_test.spec.ts"
        if language == "typescript"
        else "tests/generated_test.spec.js"
    )
    default_cmd = (
        f"pytest {default_file}"
        if language == "python"
        else f"npx playwright test {default_file}"
    )

    prompt_parts = [
        "You are an expert QA Automation Engineer generating a standalone executable test script.",
        f"Target framework: {request.framework}",
        f"Target language: {language}",
        f"Target environment: {request.target_environment}",
        base_url_line.strip(),
        "",
        "Test Requirements:",
        requirements_json,
        "",
        "Scripting Instructions:",
        request.scripting_instructions,
        "",
        "Mandatory Rules:",
        f"1. Write a clean standalone test file under `tests/` (for example `{default_file}`).",
        "2. Do NOT modify `package.json`, `playwright.config.js`, `tsconfig.json`, `pytest.ini`, `node_modules/`, or `.env`.",
        "3. Do NOT run `git` commands. Results are returned directly via API.",
        "4. Use resilient locators (role, label, placeholder, text, testId) and explicit waits/assertions; scope text assertions or use `.first()` when a message can appear in both a results table and a toast/banner (to avoid Playwright strict mode violations).",
        "5. Fix scripting-related errors without weakening assertions to mask real application failures.",
        "6. For async autocomplete/typeahead inputs, filter/wait out transient loading items with an unanchored case-insensitive regex (e.g. `/Searching|Loading/i` — never anchor exact dot counts like `\\.\\.\\.$`) before reading/clicking an option, and normalize consecutive whitespace on BOTH sides (e.g. compare `(await input.inputValue()).replace(/\\s+/g, ' ').trim()` or use a `\\s+` regex in `toHaveValue(...)`) when comparing DOM `innerText()` against `<input>` values.",
        "7. In ARIA snapshots (including Playwright MCP snapshots), trailing `*` on required field labels often comes from CSS `::after` pseudo-elements — omit trailing `*` or avoid `exact: true` with `*` when matching DOM text. Similarly, icon-font glyphs (Private-Use Unicode characters) come from CSS `::before` pseudo-elements and do not match `getByText()` — target the icon/control element structurally inside its parent container (e.g. `locator('i, svg, [role=\"button\"], button')`) instead.",
        "8. Never hardcode counts, names, IDs, dates, or other data values observed during live inspection or in a previous run (e.g. `toHaveCount(6)` for table rows); shared/demo sites change between runs. Assert relative conditions instead (e.g. count is greater than 0; for bulk `Select All` in tables where a protected row such as the currently logged-in user may stay unchecked without `disabled`, verify at least one selectable row is checked and any expected bulk-action button is visible) unless the test step itself specifies the exact value.",
        "9. Before finishing a retry, re-read the edited lines in the test file and confirm the change you describe in your summary is actually present.",
    ]

    if batch_info is not None:
        batch_idx, total_batches = batch_info
        code_lang = "python" if language == "python" else "typescript" if language == "typescript" else "javascript"
        if failure_context:
            prompt_parts.extend(
                [
                    "",
                    f"Incremental Batch Retry (Batch {batch_idx} of {total_batches}):",
                    f"Edit the existing `{default_file}` currently on disk to fix ONLY the failing line below. "
                    f"Do NOT rewrite Batch {batch_idx} from scratch and do NOT discard fixes made in earlier batches or earlier retries of this batch.",
                ]
            )
        elif verified_script:
            prompt_parts.extend(
                [
                    "",
                    f"Incremental Batch Generation (Batch {batch_idx} of {total_batches}):",
                    "The earlier batch(es) already PASSED validation. Their exact verified script is below and is LOCKED:",
                    f"```{code_lang}",
                    verified_script.rstrip(),
                    "```",
                    "Keep ALL already-passing earlier steps and assertions unchanged (do NOT rewrite, remove, or break them). "
                    f"Append ONLY the new steps listed above for Batch {batch_idx} inside the same test body (reusing existing variables/locators where helpful).",
                ]
            )
        else:
            prompt_parts.extend(
                [
                    "",
                    f"Incremental Batch Generation (Batch {batch_idx} of {total_batches}):",
                    f"Generate `{default_file}` containing ONLY the steps listed above for Batch {batch_idx}. "
                    "Use the overall test title in `test(...)` without adding `(Batch 1)` or batch numbers to the title. "
                    "Later batches will append the remaining steps into this same test file, so keep the test structure clean and use clear variable names for shared UI containers/controls. "
                    "Do NOT invent or include future steps not listed above.",
                ]
            )

    if use_playwright_mcp:
        prompt_parts.extend(
            [
                "",
                "Live Browser Inspection (Playwright MCP):",
                (
                    "Playwright MCP browser tools are enabled for this retry. Make minimal targeted edits to fix only the failing step "
                    "and do NOT rewrite already-passing earlier steps. If the same step fails twice with `strict mode violation` or "
                    "`element(s) not found` (or involves a custom widget like a chip, toggle, or checkbox), use Playwright MCP's "
                    "`browser_evaluate` to inspect the element's `outerHTML` so you verify the exact DOM hierarchy instead of guessing; "
                    "otherwise avoid re-walking the entire app unnecessarily."
                    if failure_context
                    else "Playwright MCP browser tools are enabled for this attempt. Before writing the test file, "
                    "use the Playwright MCP browser tools to walk through the target URL and steps live so you can inspect "
                    "exact roles/names, chip close controls, autocomplete timing, toggles, and real DOM structure instead of guessing selectors."
                ),
                f"Ignore any Playwright MCP snapshot files, screenshots, or logs when creating `{default_file}`, and do not place them under `tests/`.",
            ]
        )

    if previous_failures:
        prompt_parts.extend(
            [
                "",
                "Earlier Failed Attempts (do NOT repeat these failed locators or approaches):",
                *[f"- {item}" for item in previous_failures],
            ]
        )

    if failure_context:
        prompt_parts.extend(
            [
                "",
                "Previous Test Execution Failure Output:",
                failure_context[:4000],
                "",
                "Fix only scripting-related issues (selectors, waits, imports, syntax, or test setup). "
                "Keep already-passing earlier steps unchanged and make minimal targeted edits to fix the failing line. "
                "Do NOT weaken or alter assertions to mask real application bugs.",
            ]
        )

    if aria_snapshot:
        prompt_parts.extend(
            [
                "",
                "Captured Page ARIA Snapshot on Failure (roles, labels, accessible names):",
                aria_snapshot,
                "",
                "Use the exact accessible roles, labels, and names from this ARIA snapshot when fixing selectors. "
                "Prefer Playwright semantic/text-anchored locators (e.g. getByRole, getByLabel, getByText, or anchoring from visible text) "
                "rather than guessing CSS wrapper class names, and click the visible toggle/label/control when a native input is visually hidden. "
                "Remember Rule 7: omit CSS `::after` trailing `*` and never match CSS `::before` icon-font glyphs with `getByText()`.",
            ]
        )

    if failure_dom_html:
        prompt_parts.extend(
            [
                "",
                "Captured Live DOM HTML Snippet on Failure (around the failing element, already authenticated):",
                "```html",
                failure_dom_html.strip(),
                "```",
                "Use the exact HTML tags, class names, and parent/child nesting shown above when fixing custom widgets "
                "(chips, icons, toggles, checkboxes) — do NOT guess tag names or CSS classes.",
            ]
        )

    prompt_parts.extend(
        [
            "",
            "At the very end of your response, output a single JSON object inside a ```json code block with this exact schema:",
            "{",
            '  "action_taken": "generated",',
            f'  "matched_scripts": ["{default_file}"],',
            f'  "test_command": "{default_cmd}",',
            '  "summary": "Brief summary of the generated test script."',
            "}",
        ]
    )
    return "\n".join(part for part in prompt_parts if part is not None)


def extract_structured_json(text: str) -> Dict[str, Any]:
    """Extract the trailing structured summary JSON from agent output."""
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = list(reversed(fenced)) + [text.strip()]
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return {}


def build_cli_env(bin_value: str) -> Dict[str, str]:
    """Build subprocess environment ensuring an explicit binary's folder is on PATH."""
    env = os.environ.copy()
    bin_path = Path(bin_value)
    if bin_path.is_absolute():
        bin_dir = str(bin_path.parent)
        existing_path = env.get("PATH", "")
        if bin_dir not in existing_path.split(os.pathsep):
            env["PATH"] = f"{bin_dir}{os.pathsep}{existing_path}" if existing_path else bin_dir
    return env


def build_response_from_text(
    final_text: str,
    token_usage: TokenUsage,
    raw_events_count: int,
    prompt: Optional[str] = None,
) -> CodexResponse:
    """Convert raw agent text and token counts into a normalized CodexResponse."""
    structured = extract_structured_json(final_text)
    return CodexResponse(
        action_taken=str(structured.get("action_taken", "generated")),
        matched_scripts=[str(p) for p in structured.get("matched_scripts", [])],
        test_command=structured.get("test_command"),
        summary=str(structured.get("summary", final_text[:500])),
        token_usage=token_usage,
        raw_events_count=raw_events_count,
        prompt=prompt,
    )

