from fastapi import FastAPI

from app.pipeline import MoEPipeline
from app.schemas import FeedbackRequest, FeedbackResponse, InferenceRequest, InferenceResponse, PhaseStatus

app = FastAPI(title="MoE Critic-Router System", version="1.0.0")
pipeline = MoEPipeline()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/infer", response_model=InferenceResponse)
async def infer(payload: InferenceRequest) -> InferenceResponse:
    return await pipeline.infer(
        text=payload.text,
        context=payload.metadata,
        use_learned_router=payload.use_learned_router,
        max_reroutes=payload.max_reroutes,
    )


@app.post("/feedback", response_model=FeedbackResponse)
async def feedback(payload: FeedbackRequest) -> FeedbackResponse:
    return await pipeline.feedback(
        text=payload.text,
        user_feedback=payload.user_feedback,
        metadata=payload.metadata,
        use_learned_router=payload.use_learned_router,
    )


@app.get("/phase-status", response_model=PhaseStatus)
async def phase_status() -> PhaseStatus:
    status = pipeline.phase_status()
    return PhaseStatus(**status)
