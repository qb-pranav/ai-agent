# AI Scripting Agent — High-Level Workflow

This service turns plain-English test steps (like a login or checkout flow) into a verified, runnable Playwright (JavaScript/TypeScript) or Pytest (Python) test script, and returns the script directly through an HTTP API.


## Step-by-Step

### 1. Submit a Job
A user or upstream system sends a `POST /api/v1/jobs` request containing:
- The target website URL (and optional login credentials or test parameters).
- The ordered list of test steps and expected results.
- The desired output language (`JS`, `TS`, or `PY`).

The API immediately saves the job in SQLite (`data/jobs.db`) and replies with `202 Accepted` and a `job_id`. The client can poll `GET /api/v1/jobs/{job_id}` at any time to check progress (or `GET /health` to verify the service is up).

### 2. Prepare an Isolated Workspace
A background worker picks up the queued job and creates a fresh, temporary folder (`workspaces/<job_id>/`) with:
- A `tests/` folder for the generated script.
- A ready-to-use `package.json` and `playwright.config.js` (configured for headless Chromium with a 10-second action timeout and 30-second navigation timeout), linked to a shared `node_modules` cache so dependencies don't have to be reinstalled on every job.
- No Git repositories are cloned or pushed — everything runs standalone and the final script text is returned via the API.

### 3. Break Long Flows into Small Batches
Complex flows with many UI widgets (dropdowns, chips, autocompletes, toggles, tables) are hard for an AI model to get right in a single shot.
- If the test has more steps than `STEP_BATCH_SIZE`, the agent splits them into small sequential batches (for example, 3 steps at a time).
- Short tests run as a single batch.

### 4. Generate or Append the Test Script
For the current batch, the agent invokes the configured AI CLI (`codex` or `gemini`, chosen via `AGENT_PROVIDER`):
- **Batch 1:** Writes a clean standalone test file under `tests/` covering only Batch 1's steps.
- **Batch 2+:** Receives the **locked, already-passing script** from earlier batches and appends only the new batch's steps inside the same test without modifying earlier passing code.
- If Playwright MCP is enabled (`ENABLE_PLAYWRIGHT_MCP=true`), the AI can also open the live page to inspect elements before editing.

### 5. Security & Policy Check
Before running anything, the validator inspects every file created or modified in the workspace and blocks:
- Changes to restricted paths (such as `.git/`, `.github/`, `node_modules/`, or `.env`).
- Disallowed file extensions outside the configured allowlist (`.ts`, `.js`, `.py`, `.json`, `.md`).

### 6. Execute the Script in a Real Browser
The agent runs the generated test (`npx playwright test ...` or `pytest ...`) against the live target website in headless Chromium.
- During single-spec Playwright runs, a temporary runner hook listens for failures and saves the page's live HTML (`outerHTML`) while the browser is still logged in and sitting on the failing screen. The temporary runner is deleted immediately after the run, leaving the generated test file completely untouched.

### 7. Targeted Self-Healing Retries (Only on Failure)
If the test fails and the current batch still has retries left (`MAX_RETRIES`):
1. The agent gathers focused debugging context:
   - The Playwright failure message and stack trace.
   - A compact **ARIA accessibility snapshot** centered around the failing control.
   - A cleaned **live DOM HTML snippet** (`outerHTML`, stripped of noise like comments, inline styles, and Vue `data-v-*` attributes) showing the real HTML tags and classes around the failing element.
   - A 1-line **history of earlier failed attempts** so the AI does not repeat a locator that already failed.
2. The AI edits only the failing line in the existing test file on disk (without rewriting earlier passing steps) and re-runs the test.
3. Once the batch passes, its script is locked as the new verified baseline and the agent moves to the next batch. If retries run out, the job stops early and marks the job as `failed`.

### 8. Save Results, Clean Up & Trace
When all batches finish (or a batch fails):
- The agent extracts a line-by-line selector map from the generated script and saves the final code, test execution result, retry count, and total token usage to SQLite.
- The temporary workspace folder is deleted (`CLEANUP_WORKSPACE=true`).
- If Langfuse is enabled (`LANGFUSE_ENABLED=true`), the full trace (prompts with secrets masked, per-attempt token/cost usage, test validation runs, failure snapshots, and pass/fail scores) is flushed to Langfuse.
- Calling `GET /api/v1/jobs/{job_id}` returns the complete result, including the runnable test script in `data` / `code`.

---

## Key Configuration Knobs (`.env`)

| Setting | Purpose |
|---|---|
| `AGENT_PROVIDER` | Selects `codex` or `gemini` CLI |
| `CODEX_MODEL` / `GEMINI_MODEL` | Model used for script generation and fixes |
| `STEP_BATCH_SIZE` | Number of steps per incremental batch (`0` disables batching) |
| `MAX_RETRIES` | Maximum self-healing retries per batch |
| `CAPTURE_ARIA_SNAPSHOT_ON_FAILURE` | Captures compact accessibility tree on test failure |
| `CAPTURE_FAILURE_DOM_ON_FAILURE` | Captures cleaned authenticated `outerHTML` snippet on test failure |
| `ENABLE_PLAYWRIGHT_MCP` / `PLAYWRIGHT_MCP_MODE` | Optional live browser inspection (`always`, `on_retry`, or `off`) |
| `LANGFUSE_ENABLED` | Enables end-to-end tracing, token tracking, and cost monitoring |

