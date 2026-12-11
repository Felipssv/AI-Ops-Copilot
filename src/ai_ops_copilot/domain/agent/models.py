from enum import StrEnum
from typing import Any, Literal
from pydantic import BaseModel, Field

class AllowedToolName(StrEnum):
    GET_OVERVIEW = "get_overview"
    COMPARE_GROUPS = "compare_groups"
    PREDICT_DELAY_RISK = "predict_delay_risk"
    GET_MODEL_EVALUATION = "get_model_evaluation"

class EvidenceType(StrEnum):
    FACT = "fact"
    INTERPRETATION = "interpretation"
    HYPOTHESIS = "hypothesis"
    RECOMMENDATION = "recommendation"
    LIMITATION = "limitation"

class ToolCallRequest(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)

class ToolCallRecord(BaseModel):
    call_id: str
    tool_name: AllowedToolName
    arguments: dict[str, Any] = Field(default_factory=dict)
    duration_ms: int = Field(ge=0)
    result: dict[str, Any] = Field(default_factory=dict)

class EvidenceItem(BaseModel):
    type: EvidenceType
    statement: str
    result_reference: str | None = None


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)

class LLMTurnResponse(BaseModel):
    action: Literal["call_tool", "final_answer"]
    tool_call: ToolCallRequest | None = None
    answer: str | None = None
    evidence: list[EvidenceItem] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

class AgentResponse(BaseModel):
    run_id: str
    question: str
    dataset_id: str
    status: Literal["completed", "failed"] = "completed"
    answer: str
    evidence: list[EvidenceItem] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    model_name: str
    total_duration_ms: int = Field(ge=0)