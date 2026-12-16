import json
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class GuidanceStep(BaseModel):
    """Single step from a codegen-style guidance payload."""

    step_number: int
    step: str = Field(..., min_length=1)
    expected_result: Optional[str] = Field(default=None)


class CodegenJsonData(BaseModel):
    """Structured `json_data` payload matching the codegen service contract."""

    objective: str = Field(..., min_length=1)
    web_url: str = Field(..., min_length=1)
    guidance: List[GuidanceStep] = Field(..., min_length=1)
    output_format: Optional[str] = Field(default="")
    params: Dict[str, Any] = Field(default_factory=dict)
    is_login_needed: bool = Field(default=False)
    user_name: Optional[str] = Field(default=None)
    password: Optional[str] = Field(default=None)

    @field_validator("objective", "web_url")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank")
        return stripped


class TestRequirement(BaseModel):
    """Structured test requirement supplied by an external client."""

    id: Optional[str] = Field(default=None, description="Optional requirement identifier")
    title: str = Field(..., min_length=1, description="Short requirement title")
    description: Optional[str] = Field(default=None, description="Detailed requirement description")
    steps: List[str] = Field(default_factory=list, description="Optional ordered test steps")
    expected_result: Optional[str] = Field(default=None, description="Expected outcome")


def _normalize_language(file_type_to_generate: Optional[str], framework: Optional[str]) -> str:
    raw = str(file_type_to_generate or "").strip().lower()
    if raw in {"py", "python"}:
        return "python"
    if raw in {"js", "javascript"}:
        return "javascript"
    if raw in {"ts", "typescript"}:
        return "typescript"
    fw = str(framework or "").strip().lower()
    if "pytest" in fw or "python" in fw:
        return "python"
    return "javascript"


class JobCreateRequest(BaseModel):
    """Request payload for POST /api/v1/jobs (supports both codegen JSON and direct requirements)."""

    # Codegen-compatible input fields
    file_type_to_generate: Optional[str] = Field(default="JS", description="JS | PY | javascript | python")
    json_data: Optional[Union[CodegenJsonData, Dict[str, Any], str]] = Field(
        default=None,
        description="Codegen-compatible test specification payload",
    )
    genai_params: Optional[Dict[str, Any]] = Field(default=None)
    org_id: Optional[str] = Field(default=None)

    # Direct scripting input fields (optional when json_data is provided)
    target_environment: Optional[str] = Field(
        default=None,
        description="Target environment URL (e.g. https://opensource-demo.orangehrmlive.com/)",
    )
    test_requirements: List[Union[TestRequirement, str]] = Field(
        default_factory=list,
        description="One or more test requirements to generate",
    )
    scripting_instructions: Optional[str] = Field(
        default=None,
        description="Additional instructions for test scripting and conventions",
    )
    framework: str = Field(default="playwright", description="Target automation framework")
    base_url: Optional[str] = Field(default=None, description="Optional explicit application base URL")
    test_command: Optional[str] = Field(
        default=None,
        description="Optional override for test execution command",
    )

    @model_validator(mode="after")
    def normalize_inputs(self) -> "JobCreateRequest":
        parsed_json_data: Optional[CodegenJsonData] = None
        if self.json_data is not None:
            raw_json = self.json_data
            if isinstance(raw_json, str):
                try:
                    raw_json = json.loads(raw_json)
                except json.JSONDecodeError as exc:
                    raise ValueError("json_data must be valid JSON") from exc
            if isinstance(raw_json, CodegenJsonData):
                parsed_json_data = raw_json
            elif isinstance(raw_json, dict):
                parsed_json_data = CodegenJsonData.model_validate(raw_json)
            else:
                raise ValueError("json_data must be a JSON object")
            self.json_data = parsed_json_data

            if not self.target_environment:
                self.target_environment = parsed_json_data.web_url
            if not self.base_url and parsed_json_data.web_url.startswith(("http://", "https://")):
                self.base_url = parsed_json_data.web_url.rstrip("/")

            if not self.test_requirements:
                formatted_steps = [
                    (
                        f"Step {step.step_number}: {step.step}"
                        + (f" (Expected: {step.expected_result})" if step.expected_result else "")
                    )
                    for step in parsed_json_data.guidance
                ]
                last_expected = next(
                    (s.expected_result for s in reversed(parsed_json_data.guidance) if s.expected_result),
                    None,
                )
                extra_desc_parts = [f"Target URL: {parsed_json_data.web_url}"]
                if parsed_json_data.is_login_needed:
                    extra_desc_parts.append(
                        f"Login required (username={parsed_json_data.user_name or ''}, "
                        f"password={parsed_json_data.password or ''})"
                    )
                if parsed_json_data.params:
                    extra_desc_parts.append(f"Parameters: {json.dumps(parsed_json_data.params)}")
                if parsed_json_data.output_format:
                    extra_desc_parts.append(f"Output format context: {parsed_json_data.output_format}")

                self.test_requirements = [
                    TestRequirement(
                        title=parsed_json_data.objective,
                        description="\n".join(extra_desc_parts),
                        steps=formatted_steps,
                        expected_result=last_expected,
                    )
                ]

        language = _normalize_language(self.file_type_to_generate, self.framework)
        if not self.target_environment or not self.target_environment.strip():
            raise ValueError("Either json_data.web_url or target_environment is required")
        self.target_environment = self.target_environment.strip()

        if not self.test_requirements:
            raise ValueError("Either json_data.guidance or test_requirements is required")

        if not self.scripting_instructions or not self.scripting_instructions.strip():
            if language == "python":
                self.scripting_instructions = (
                    "Generate a clean standalone pytest-playwright Python test file under tests/ "
                    "using resilient locators and explicit assertions."
                )
            elif language == "typescript":
                self.scripting_instructions = (
                    "Generate a clean standalone Playwright TypeScript (.spec.ts) test file under tests/ "
                    "using resilient locators and explicit assertions."
                )
            else:
                self.scripting_instructions = (
                    "Generate a clean standalone Playwright JavaScript (.spec.js) test file under tests/ "
                    "using resilient locators and explicit assertions."
                )
        else:
            self.scripting_instructions = self.scripting_instructions.strip()

        return self

    @property
    def target_language(self) -> str:
        return _normalize_language(self.file_type_to_generate, self.framework)


class TokenUsage(BaseModel):
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class GeneratedFileInfo(BaseModel):
    path: str
    change_type: str  # created | modified | reused | deleted
    content: Optional[str] = None


class ExecutionResult(BaseModel):
    passed: bool
    exit_code: int
    command: str
    total_tests: int = 0
    passed_tests: int = 0
    failed_tests: int = 0
    skipped_tests: int = 0
    duration_seconds: float = 0.0
    output_summary: str = ""
    aria_snapshot: Optional[str] = None


class JobAcceptedResponse(BaseModel):
    job_id: str
    document_key: str
    status: JobStatus
    created_at: datetime
    message: str = "Codegeneration has started"


class JobStatusResponse(BaseModel):
    job_id: str
    document_key: str
    status: JobStatus
    message: str  # Processing | Completed | Error
    created_at: datetime
    updated_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    model: str
    action_taken: Optional[str] = None  # reused | generated | extended
    matched_scripts: List[str] = Field(default_factory=list)
    data: Optional[str] = None
    code: Optional[str] = None
    selectors: Dict[str, Any] = Field(default_factory=dict)
    generated_files: List[GeneratedFileInfo] = Field(default_factory=list)
    execution_result: Optional[ExecutionResult] = None
    token_usage: Optional[TokenUsage] = None
    retries_used: int = 0
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    service: str
    database: str
    model: str
