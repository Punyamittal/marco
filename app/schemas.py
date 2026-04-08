from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class InferenceRequest(BaseModel):
    text: str = Field(..., min_length=1, description="User prompt or input text")
    metadata: Dict[str, Any] = Field(default_factory=dict)
    use_learned_router: bool = True
    max_reroutes: int = Field(default=2, ge=0, le=3)


class TokenPacket(BaseModel):
    text: str
    embedding: List[float]
    tag: str
    context: Dict[str, Any] = Field(default_factory=dict)


class ExpertAssignment(BaseModel):
    expert_id: str
    weight: float


class ExpertOutput(BaseModel):
    expert_id: str
    response: str
    confidence: float
    latency_ms: int
    token_count: int


class CriticScore(BaseModel):
    quality: float
    confidence: float
    combined: float


class AgreementReport(BaseModel):
    agreement: float
    majority_response: str
    outliers: List[str] = Field(default_factory=list)


class GuardrailReport(BaseModel):
    passed: bool
    penalty_score: float
    notes: List[str] = Field(default_factory=list)


class RoutingTrace(BaseModel):
    mode: str
    tag: str
    selected_experts: List[str]
    reroute_count: int = 0
    reasons: List[str] = Field(default_factory=list)


class Explanation(BaseModel):
    top_features: List[Dict[str, Any]] = Field(default_factory=list)
    token_weights: List[Dict[str, Any]] = Field(default_factory=list)
    expert_used: Optional[str] = None
    routing_reason: Optional[RoutingTrace] = None
    critic_score: Optional[CriticScore] = None


class RewardSignal(BaseModel):
    critic_score: float
    agreement: float
    guardrail_pen: float
    user_feedback: float = 0.0
    total: float


class InferenceLog(BaseModel):
    text: str
    selected_expert: Optional[str] = None
    routing_trace: Optional[RoutingTrace] = None
    reward: Optional[RewardSignal] = None


class FeedbackRequest(BaseModel):
    text: str = Field(..., min_length=1)
    user_feedback: float = Field(..., ge=-1.0, le=1.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    use_learned_router: bool = True


class FeedbackResponse(BaseModel):
    reward: RewardSignal
    updated_router_bias: Dict[str, float]
    critic_threshold: float
    feedback_events_seen: int


class PhaseStatus(BaseModel):
    phase: int
    phase_name: str
    enabled_features: List[str]


class InferenceResponse(BaseModel):
    packet: TokenPacket
    assignments: List[ExpertAssignment]
    outputs: List[ExpertOutput]
    selected_output: Optional[ExpertOutput] = None
    critic: Optional[CriticScore] = None
    agreement: Optional[AgreementReport] = None
    guardrails: Optional[GuardrailReport] = None
    routing_trace: Optional[RoutingTrace] = None
    explanation: Optional[Explanation] = None
