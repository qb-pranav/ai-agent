# AI Scripting Agent

Independent AI-powered test scripting service built with **Python**, **FastAPI**, **SQLite**, and **Codex CLI** (`codex exec`) / **Gemini CLI** (`gemini`).

## Architecture

```text
ai-agent/
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
├── app/
│   ├── main.py                      # FastAPI application & worker lifespan
│   ├── config.py                    # Environment-based configuration
│   ├── api/
│   │   ├── routes.py                # POST /api/v1/jobs, GET /api/v1/jobs/{job_id}, GET /health
│   │   └── schemas.py               # Pydantic request/response schemas (codegen-compatible)
│   ├── db/
│   │   └── repository.py            # Thread-safe SQLite persistence (WAL mode)
│   ├── services/
│   │   ├── agent_base.py            # Shared prompt builder, JSON extraction & PATH helpers
│   │   ├── workspace_manager.py     # Isolated per-job Playwright/pytest workspace & file diffing
│   │   ├── codex_adapter.py         # Non-interactive `codex exec --json` & JSONL parser
│   │   ├── gemini_adapter.py        # Non-interactive `gemini --yolo --output-format json` adapter
│   │   ├── script_validator.py      # Policy checks, test runner, ARIA failure snapshot & selectors
│   │   ├── langfuse_tracker.py      # Fail-safe Langfuse v5 tracing, usage, cost & score reporting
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
- `POST /api/v1/jobs` — Submit a codegen-style or direct scripting request; returns `202 Accepted` with `job_id` / `document_key`.
- `GET /api/v1/jobs/{job_id}` — Poll job status and retrieve the generated script (`data` / `code` / `generated_files[].content`), `selectors`, `execution_result`, and `token_usage`.

### Example `POST /api/v1/jobs` Payload (Codegen Format)

```json
{
  "file_type_to_generate": "JS",
  "json_data": {
    "objective": "Verify redirection to Dashboard after going to PIM module",
    "web_url": "https://opensource-demo.orangehrmlive.com/",
    "guidance": [
      {
        "step_number": 0,
        "step": "Navigate to the OrangeHRM login page.",
        "expected_result": "The OrangeHRM login form should be displayed."
      }
    ],
    "output_format": "{'is_downloaded':''}",
    "params": {}
  },
  "org_id": "demo-org"
}
```

## Setup & Local Execution

1. **Create a virtual environment and install dependencies:**

   ```bash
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
   - `CAPTURE_ARIA_SNAPSHOT_ON_FAILURE=true` — captures a compact ARIA snapshot on failed test runs before retrying
   - `LANGFUSE_ENABLED=false` — set `true` with `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` to trace jobs, token usage, and test outcomes in Langfuse
   - `MAX_RETRIES=2` — bounded retries for scripting-related errors

3. **Run the unit & integration test suite:**

   ```bash
   pytest -v
   ```

4. **Start the service:**

   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
