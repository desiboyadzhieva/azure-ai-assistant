"""
FastAPI application — HTTP interface over the agent and RAG pipeline.

Endpoints:
  POST /ask          → RAG-only answer (fast, no tool calls)
  POST /agent        → Full agent with tool use
  POST /predict      → Direct failure prediction
  GET  /health       → Liveness check
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from agents.graph import run_agent
from rag.pipeline import RAGPipeline
from analytics.predict import predict_failure

app = FastAPI(
    title="cmpy Equipment AI Assistant",
    description="RAG + AI Agents for CVD semiconductor equipment support",
    version="1.0.0",
)

_rag = RAGPipeline()


# ── Request / Response models ──────────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)


class AgentRequest(BaseModel):
    message: str = Field(..., min_length=3, max_length=2000)


class PredictRequest(BaseModel):
    temperature_celsius: float = Field(..., ge=500, le=1600)
    pressure_mtorr: float = Field(..., ge=0, le=200)
    gas_flow_sccm: float = Field(..., ge=0, le=2000)
    hours_since_maintenance: int = Field(..., ge=0, le=8760)


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(req: QuestionRequest):
    """RAG-only: retrieve relevant docs and generate answer. ~2–4s."""
    result = _rag.ask(req.question)
    return {"answer": result.answer, "sources": result.sources}


@app.post("/agent")
def agent(req: AgentRequest):
    """
    Full ReAct agent: may call search_documentation and/or predict_failure
    depending on the message. Slower (~5–15s) but handles complex multi-step questions.
    """
    try:
        answer = run_agent(req.message)
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict")
def predict(req: PredictRequest):
    """Direct failure prediction from sensor readings."""
    result = predict_failure(
        temperature_celsius=req.temperature_celsius,
        pressure_mtorr=req.pressure_mtorr,
        gas_flow_sccm=req.gas_flow_sccm,
        hours_since_maintenance=req.hours_since_maintenance,
    )
    return result
