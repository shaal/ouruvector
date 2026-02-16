"""
OuroVector Inference Service
============================
FastAPI application that exposes the OuroEngine for looped latent-recurrent
reasoning.  Endpoints:

  GET  /health  -- readiness / model status
  POST /reason  -- run Ouro reasoning loop

Start with:
    python main.py                  # lazy-load model on first request
    python main.py --preload        # load model at startup
    python main.py --model 2.6B     # use the 2.6B variant
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ouro_engine import OuroEngine, create_engine

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("ouro_service")

# ---------------------------------------------------------------------------
# Request / Response schemas  (mirror the shared TS types)
# ---------------------------------------------------------------------------


class OuroReasonRequest(BaseModel):
    """Inbound reasoning request."""

    context: str = Field(
        ...,
        description="Retrieved document context to condition on.",
    )
    question: str = Field(
        ...,
        description="The user question to answer.",
    )
    max_loops: int = Field(
        default=8,
        ge=1,
        le=64,
        description="Maximum recurrent loop iterations.",
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature (0 = greedy).",
    )


class LoopTraceItem(BaseModel):
    loop: int
    entropy: float
    gate_value: float


class OuroReasonResponse(BaseModel):
    """Outbound reasoning result."""

    answer: str
    loops_used: int
    exit_reason: str
    confidence: float
    trace: list[LoopTraceItem] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: Optional[str] = None
    device: Optional[str] = None
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Application state (singleton engine)
# ---------------------------------------------------------------------------

_engine: Optional[OuroEngine] = None
_cli_args: Optional[argparse.Namespace] = None


def _get_engine() -> OuroEngine:
    """Return the singleton engine, creating it lazily if needed."""
    global _engine
    if _engine is not None:
        return _engine

    args = _cli_args
    model_name: Optional[str] = None
    if args and args.model:
        model_name = args.model

    _engine = create_engine(model_name=model_name, preload=False)
    return _engine


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Optionally pre-load the model during startup."""
    engine = _get_engine()

    if _cli_args and _cli_args.preload:
        logger.info("--preload flag set: loading model at startup...")
        engine.load()
        if engine.load_error:
            logger.error("Model failed to load: %s", engine.load_error)
        else:
            logger.info("Model ready: %s on %s", engine.model_name, engine.device)
    else:
        logger.info("Lazy-load mode: model will load on first /reason request.")

    yield

    logger.info("Shutting down OuroVector inference service.")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="OuroVector Inference Service",
    version="0.1.0",
    description=(
        "Looped latent-recurrent reasoning engine for OuroVector. "
        "Wraps Ouro / compatible models with an entropy-gated inference loop."
    ),
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Return current service and model status."""
    engine = _get_engine()

    if engine.is_loaded:
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name=engine.model_name,
            device=str(engine.device),
        )

    if engine.load_error:
        return HealthResponse(
            status="error",
            model_loaded=False,
            error=engine.load_error,
        )

    return HealthResponse(
        status="idle",
        model_loaded=False,
        model_name=engine.model_name,
        error=None,
    )


@app.post("/reason", response_model=OuroReasonResponse)
async def reason(request: OuroReasonRequest) -> OuroReasonResponse:
    """Run looped Ouro reasoning on the given context + question.

    If the model has not been loaded yet (lazy mode), this endpoint triggers
    the download / load on the first call.
    """
    engine = _get_engine()

    # Lazy-load if necessary
    if not engine.is_loaded:
        logger.info("First request received -- loading model now...")
        engine.load()

    if engine.load_error:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Model is not available: {engine.load_error}. "
                "Please download the model weights first."
            ),
        )

    # Validate inputs
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="Question must not be empty.")

    try:
        result = engine.reason(
            context=request.context,
            question=request.question,
            max_loops=request.max_loops,
            temperature=request.temperature,
        )
    except torch.cuda.OutOfMemoryError:
        logger.exception("CUDA out of memory during inference.")
        raise HTTPException(
            status_code=503,
            detail="GPU out of memory. Try reducing max_loops or use a smaller model.",
        )
    except Exception as exc:
        logger.exception("Inference failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Inference error: {exc}",
        )

    return OuroReasonResponse(
        answer=result.answer,
        loops_used=result.loops_used,
        exit_reason=result.exit_reason,
        confidence=result.confidence,
        trace=[
            LoopTraceItem(
                loop=t.loop,
                entropy=t.entropy,
                gate_value=t.gate_value,
            )
            for t in result.trace
        ],
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OuroVector Inference Service",
    )
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Load the model at startup instead of on first request.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Model to load. Accepts a full HuggingFace ID or short alias "
            "(1.4B, 2.6B). Defaults to MODEL_NAME env var or Ouro-1.4B."
        ),
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Bind address (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8000")),
        help="Bind port (default: 8000).",
    )
    return parser.parse_args()


def main() -> None:
    global _cli_args
    _cli_args = _parse_args()

    logger.info(
        "Starting OuroVector inference service on %s:%d",
        _cli_args.host,
        _cli_args.port,
    )

    uvicorn.run(
        app,
        host=_cli_args.host,
        port=_cli_args.port,
        log_level=LOG_LEVEL.lower(),
    )


if __name__ == "__main__":
    main()
