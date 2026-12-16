from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class TestRequirement(BaseModel):
    """Structured test requirement supplied by an external client."""

    id: Optional[str] = Field(default=None, description="Optional requirement identifier")
    title: str = Field(..., min_length=1, description="Short requirement title")
    description: Optional[str] = Field(default=None, description="Detailed requirement description")
    steps: List[str] = Field(default_factory=list, description="Optional ordered test steps")
    expected_result: Optional[str] = Field(default=None, description="Expected outcome")


class JobCreateRequest(BaseModel):
    """Request payload for POST /api/v1/jobs."""

    repo_url: str = Field(..., min_length=1, description="Git repository URL")
    branch: str = Field(..., min_length=1, description="Authorized target Git branch")
    target_environment: str = Field(
        ...,
        min_length=1,
        description="Target environment name or URL (e.g. staging, https://www.saucedemo.com)",
    )
    test_requirements: List[Union[TestRequirement, str]] = Field(
        ...,
        min_length=1,
        description="One or more test requirements to validate, reuse, or generate",
    )
    scripting_instructions: str = Field(
        ...,
        min_length=1,
        description="Additional instructions for test scripting and conventions",
    )
    framework: str = Field(default="playwright", description="Target automation framework")
    base_url: Optional[str] = Field(default=None, description="Optional explicit application base URL")
    test_command: Optional[str] = Field(
        default=None,
        description="Optional override for test execution command",
    )

    @field_validator("repo_url", "branch", "target_environment", "scripting_instructions")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank")
        return stripped


class TokenUsage(BaseModel):
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class GeneratedFileInfo(BaseModel):
    path: str
    change_type: str  # created | modified | reused | deleted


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


class GitResult(BaseModel):
    commit_id: Optional[str] = None
    push_status: str = "not_pushed"  # pushed | skipped_no_changes | failed | not_pushed
    branch: str = ""


class JobAcceptedResponse(BaseModel):
    job_id: str
    status: JobStatus
    created_at: datetime
    message: str = "Scripting job accepted for asynchronous processing"


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    model: str
    action_taken: Optional[str] = None  # reused | generated | extended
    matched_scripts: List[str] = Field(default_factory=list)
    generated_files: List[GeneratedFileInfo] = Field(default_factory=list)
    execution_result: Optional[ExecutionResult] = None
    git_result: Optional[GitResult] = None
    token_usage: Optional[TokenUsage] = None
    retries_used: int = 0
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    service: str
    database: str
    model: str

