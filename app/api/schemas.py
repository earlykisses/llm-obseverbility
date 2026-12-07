"""Public API contract (OpenAPI docs at /docs in non-production environments)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.config import get_settings

ID_PATTERN = r"^[A-Za-z0-9._:@-]{1,128}$"


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{"question": "What was 3M's FY2018 capital expenditure?", "session_id": "s-123"}]
        },
    )
    question: str = Field(min_length=1, description="The user's question")
    session_id: str | None = Field(None, pattern=ID_PATTERN, description="Groups turns of one conversation")
    user_id: str | None = Field(None, pattern=ID_PATTERN, description="End user, for per-user analytics")
    history: list[Message] = Field(
        default_factory=list,
        max_length=20,
        description="Previous turns, oldest first. Optional: with a session_id the server keeps the history itself.",
    )

    @field_validator("question")
    @classmethod
    def _question(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be blank")
        limit = get_settings().max_question_chars
        if len(v) > limit:
            raise ValueError(f"question is longer than {limit} characters")
        return v

    @field_validator("history")
    @classmethod
    def _history(cls, v: list[Message]) -> list[Message]:
        limit = get_settings().max_history_chars
        if sum(len(m.content) for m in v) > limit:
            raise ValueError(f"history is longer than {limit} characters in total")
        return v


class Source(BaseModel):
    doc_name: str
    page: int = Field(description="1-based page number in the filing")
    company: str = ""
    score: float
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    status: Literal["ok", "no_context", "blocked", "llm_error", "retrieval_error", "overloaded"]
    sources: list[Source]
    model: str | None = None
    cached: bool = False
    trace_id: str | None = None
    trace_url: str | None = None
    request_id: str
    latency_ms: int


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trace_id: str = Field(pattern=r"^[0-9a-f]{32}$", description="X-Trace-Id of the answer being rated")
    value: Literal[0, 1] = Field(description="1 = helpful, 0 = not helpful")
    comment: str | None = Field(None, max_length=1000)


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str | None = None
    details: list[dict] | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
