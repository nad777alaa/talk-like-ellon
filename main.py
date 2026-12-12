"""FastAPI service for the quantized "Talk Like Elon" model (CPU, llama.cpp)."""
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from pydantic import BaseModel, Field, field_validator

from app import config


# ---------- Request / response schemas (validation -> 422 on any violation) ----------
class ChatRequest(BaseModel):
    question: str = Field(..., max_length=2000)
    max_new_tokens: int = Field(256, ge=1, le=512, strict=True)
    temperature: float = Field(0.7, ge=0.0, le=1.5, strict=True)
    seed: Optional[int] = Field(None, strict=True)

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be empty")
        return v


class ChatResponse(BaseModel):
    answer: str
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    model: str
    base_model: str
    quantization: str


# ---------- App lifecycle: the model is loaded ONCE, at startup ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = hf_hub_download(repo_id=config.HF_REPO_ID, filename=config.GGUF_FILENAME)
    app.state.llm = Llama(
        model_path=model_path,
        n_ctx=config.N_CTX,
        n_threads=os.cpu_count() or 2,
        n_gpu_layers=0,  # CPU only
        verbose=False,
    )
    app.state.lock = threading.Lock()  # llama.cpp contexts are not thread-safe
    yield
    app.state.llm = None


app = FastAPI(
    title="Talk Like Elon",
    description="Quantized (Q4_K_M) fine-tuned small LLM that answers in the style of Elon Musk. "
    "It is an AI simulation and can say things he never said.",
    version="1.0.0",
    lifespan=lifespan,
)

# The browser UI calls this API from another origin (Codespaces port URL / localhost).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Endpoints ----------
@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model=config.HF_REPO_ID,
        base_model=config.BASE_MODEL,
        quantization=config.QUANTIZATION,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    start = time.perf_counter()
    llm = getattr(app.state, "llm", None)
    if llm is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet")

    # Single turn only: system prompt + this question, no history.
    messages = [
        {"role": "system", "content": config.SYSTEM_PROMPT},
        {"role": "user", "content": req.question},
    ]
    try:
        with app.state.lock:
            out = llm.create_chat_completion(
                messages=messages,
                max_tokens=req.max_new_tokens,
                temperature=req.temperature,  # 0.0 = greedy
                top_p=config.TOP_P,
                repeat_penalty=config.REPEAT_PENALTY,
                seed=req.seed,
            )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc

    answer = out["choices"][0]["message"]["content"].strip()
    return ChatResponse(answer=answer, latency_ms=int((time.perf_counter() - start) * 1000))
