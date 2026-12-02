"""
FastAPI application for the SafeBank Banking Support Agent (notebook Phase 8).

Run locally:   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
Run on Render: uvicorn main:app --host 0.0.0.0 --port $PORT

The API exposes no account access or transaction functionality. It accepts a question and a
non-sensitive demo session ID, and returns the agent's answer. The raw customer question is
never written to the application logs.
"""
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from safebank_agent import is_ready, phase7_support_agent, warmup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("safebank-api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the LLM, FAISS index and agents once at startup. warmup() never raises: if the
    # OpenAI key is missing or the provider is down, the service still starts and /health
    # reports agent_ready=false; model-backed answers then fail safely.
    ready = warmup()
    logger.info("startup_complete agent_ready=%s", ready)
    yield


app = FastAPI(
    title="SafeBank Banking Support Agent",
    description="Non-transactional, evidence-grounded banking support demo",
    version="1.0.0",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(default="demo-session", min_length=1, max_length=100)

    @field_validator("question", "session_id")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


@app.get("/")
def root():
    return {
        "service": "safebank-banking-support",
        "docs": "/docs",
        "health": "/health",
        "chat": "POST /chat",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "safebank-banking-support",
        "agent_ready": is_ready(),
    }


@app.post("/chat")
def chat(request: ChatRequest):
    request_id = str(uuid.uuid4())
    start = time.perf_counter()

    try:
        result = phase7_support_agent(request.question, request.session_id)

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            "request_id=%s status=%s latency_ms=%s",
            request_id,
            result.get("status", "unknown"),
            latency_ms,
        )

        return {
            "request_id": request_id,
            "status": result.get("status", "unknown"),
            "answer": result.get(
                "answer",
                "I could not safely complete the request. Please contact a bank representative.",
            ),
            "tools_used": result.get("tools_used", []),
            "latency_ms": latency_ms,
        }

    except Exception:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        # Do not log exception text, prompts, user content, or environment values.
        logger.exception(
            "request_id=%s unexpected_runtime_failure latency_ms=%s",
            request_id,
            latency_ms,
        )
        raise HTTPException(
            status_code=503,
            detail={
                "request_id": request_id,
                "message": "The banking assistant is temporarily unavailable. Please try again or contact SafeBank through its official channel.",
            },
        )
