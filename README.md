# AI Scripting Agent

Independent AI-powered test scripting service built with **Python**, **FastAPI**, **SQLite**, and **Codex CLI** (`codex exec`).

## Architecture

```text
scripting-agent/
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
├── app/
│   ├── main.py                      # FastAPI application & worker lifespan
│   ├── config.py                    # Environment-based configuration (default model: gpt-6-luna)
│   ├── api/
│   │   ├── routes.py                # POST /api/v1/jobs, GET /api/v1/jobs/{job_id}, GET /health
│   │   └── schemas.py               # Pydantic request/response schemas
│   ├── db/
│   │   └── repository.py            # Thread-safe SQLite persistence (WAL mode)
│   ├── services/
│   │   ├── agent_base.py            # Shared prompt builder, JSON extraction & PATH helpers
│   │   ├── git_manager.py           # Allowlist validation, isolated clone, Python commit/push
│   │   ├── codex_adapter.py         # Non-interactive `codex exec --json` & JSONL parser
│   │   ├── gemini_adapter.py        # Non-interactive `gemini --yolo --output-format json` adapter
│   │   ├── script_validator.py      # Path/extension policy checks & test execution
│   │   ├── reporting.py             # Token usage aggregation
│   │   └── orchestrator.py          # End-to-end job orchestration & bounded retries
│   └── worker/
│       └── background_worker.py     # Separate background worker polling SQLite
└── tests/
    ├── unit/                        # Mocked unit tests for all components
    └── integration/                 # FastAPI endpoint & worker integration tests
```

## API Endpoints

- `GET /health` — Service and SQLite availability check.
- `POST /api/v1/jobs` — Submit a scripting request; immediately returns `202 Accepted` with `job_id`.
- `GET /api/v1/jobs/{job_id}` — Poll job status and retrieve final results (no AI calls during polling).

### Example `POST /api/v1/jobs` Payload

```json
{
  "repo_url": "https://github.com/org/sample-automation.git",
  "branch": "qa/cart-removal",
  "target_environment": "https://www.saucedemo.com",
  "test_requirements": [
    {
      "id": "REQ-101",
      "title": "Cart item removal",
      "description": "Add a product to cart, remove it, and verify cart badge disappears.",
      "expected_result": "Cart is empty and badge is not visible"
    }
  ],
  "scripting_instructions": "Follow existing Page Object Model conventions in src/pages.",
  "framework": "playwright"
}
```

## Setup & Local Execution

1. **Create a virtual environment and install dependencies:**

   ```bash
   cd scripting-agent
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**

   ```bash
   cp .env.example .env
   ```

   Key settings in `.env`:
   - `AGENT_PROVIDER=codex` — `codex` (default) or `gemini`
   - `CODEX_MODEL=gpt-6-luna` (default when `AGENT_PROVIDER=codex`)
   - `GEMINI_MODEL=gemini-2.5-flash` (default when `AGENT_PROVIDER=gemini`)
   - `ALLOWED_REPOS` — comma-separated URL prefixes or exact URLs
   - `AUTHORIZED_BRANCH_PREFIXES` — comma-separated allowed branch prefixes (e.g. `qa/,feature/`)
   - `GIT_TOKEN` — optional PAT for HTTPS push/clone (injected via temporary `GIT_ASKPASS`, never logged)
   - `MAX_RETRIES=2` — bounded retries for scripting-related errors

3. **Run the unit & integration test suite:**

   ```bash
   pytest -v
   ```

4. **Start the service:**

   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

## Deployment Notes (Linux VM / GitHub Codespaces)

- Ensure `git`, `codex` CLI (authenticated), and target test runner dependencies (e.g. Node.js + Playwright browsers) are installed on the host.
- Run behind a process manager (`systemd` or `supervisord`) or container with persistent volume for `DATABASE_PATH` (`./data/jobs.db`).
- Keep `CLEANUP_WORKSPACE=true` to remove per-job cloned workspaces after completion.

