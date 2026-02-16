"""
OuroEngine -- looped latent-recurrent inference engine.

Ouro models from ByteDance use a shared-layer recurrent transformer.
Input is repeatedly passed through the same block of transformer layers
and an entropy-based exit gate decides when reasoning has converged.

This module implements a compatible inference engine that:
  1. Loads a HuggingFace causal-LM (Ouro-1.4B/2.6B or a fallback).
  2. Runs looped inference by re-injecting hidden states through the model.
  3. Monitors output-distribution entropy to trigger early exit.
  4. Returns the generated answer together with per-loop diagnostics.
"""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

logger = logging.getLogger("ouro_engine")

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

OURO_MODEL_MAP: dict[str, str] = {
    "1.4B": "ByteDance-Seed/Ouro-1.4B",
    "2.6B": "ByteDance-Seed/Ouro-2.6B",
}

FALLBACK_MODELS: Sequence[str] = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "microsoft/phi-2",
)

DEFAULT_ENTROPY_THRESHOLD: float = 0.5
DEFAULT_MAX_LOOPS: int = 8
DEFAULT_MAX_NEW_TOKENS: int = 512


@dataclass
class LoopTrace:
    """Diagnostic record for a single inference loop."""

    loop: int
    entropy: float
    gate_value: float


@dataclass
class ReasonResult:
    """Complete result returned by the engine."""

    answer: str
    loops_used: int
    exit_reason: str  # "gate" | "max_loops" | "convergence"
    confidence: float
    trace: list[LoopTrace] = field(default_factory=list)
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class OuroEngine:
    """Looped latent-recurrent inference engine compatible with Ouro models."""

    def __init__(
        self,
        model_name: str = "ByteDance-Seed/Ouro-1.4B",
        device: str = "auto",
        entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    ) -> None:
        self._model_name = model_name
        self._requested_device = device
        self._entropy_threshold = entropy_threshold

        self._model: Optional[object] = None
        self._tokenizer: Optional[object] = None
        self._device: Optional[torch.device] = None
        self._loaded = False
        self._load_error: Optional[str] = None

    # -- properties ---------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> Optional[torch.device]:
        return self._device

    # -- model loading ------------------------------------------------------

    def load(self) -> None:
        """Download / load the model and tokenizer into memory.

        Tries the requested model first, then falls back through a list of
        known-good smaller models so the service can always start.
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

        candidates = [self._model_name, *FALLBACK_MODELS]
        device = self._resolve_device()

        for candidate in candidates:
            try:
                logger.info("Attempting to load model: %s", candidate)
                tokenizer = AutoTokenizer.from_pretrained(
                    candidate,
                    trust_remote_code=True,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    candidate,
                    trust_remote_code=True,
                    torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
                    device_map="auto" if device.type == "cuda" else None,
                    low_cpu_mem_usage=True,
                )
                if device.type != "cuda":
                    model = model.to(device)

                model.eval()
                self._model = model
                self._tokenizer = tokenizer
                self._device = device
                self._model_name = candidate
                self._loaded = True
                self._load_error = None
                logger.info(
                    "Model loaded successfully: %s on %s",
                    candidate,
                    device,
                )
                return
            except Exception as exc:
                logger.warning(
                    "Failed to load %s: %s — trying next candidate.",
                    candidate,
                    exc,
                )

        self._load_error = (
            f"Could not load any model. Tried: {', '.join(candidates)}. "
            "Run `huggingface-cli download <model>` to cache a model first."
        )
        logger.error(self._load_error)

    def _resolve_device(self) -> torch.device:
        """Decide which device to use for inference."""
        req = self._requested_device
        if req == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(req)

    # -- inference ----------------------------------------------------------

    def reason(
        self,
        context: str,
        question: str,
        max_loops: int = DEFAULT_MAX_LOOPS,
        temperature: float = 0.0,
    ) -> ReasonResult:
        """Run looped latent-recurrent inference and return the answer.

        Parameters
        ----------
        context:
            Retrieved document context to condition the answer on.
        question:
            The user's question.
        max_loops:
            Maximum number of recurrent passes through the model layers.
        temperature:
            Sampling temperature for the final generation step.
            0.0 means greedy decoding.

        Returns
        -------
        ReasonResult with the generated answer, loop diagnostics, and
        confidence metadata.
        """
        if not self._loaded or self._model is None or self._tokenizer is None:
            raise RuntimeError(
                self._load_error or "Model is not loaded. Call engine.load() first."
            )

        t_start = time.perf_counter()

        prompt = self._build_prompt(context, question)
        input_ids = self._tokenize(prompt)

        trace: list[LoopTrace] = []
        exit_reason = "max_loops"
        prev_entropy: Optional[float] = None

        # Get initial hidden states from the model's embedding + first forward pass
        with torch.no_grad():
            outputs = self._model(  # type: ignore[operator]
                input_ids,
                output_hidden_states=True,
                use_cache=False,
            )
            hidden_states = outputs.hidden_states[-1]  # (batch, seq, hidden)
            logits = outputs.logits  # (batch, seq, vocab)

        for loop_idx in range(max_loops):
            with torch.no_grad():
                # Compute entropy of the distribution over the last token
                last_logits = logits[:, -1, :]  # (batch, vocab)
                entropy = self._compute_entropy(last_logits)
                log_vocab = math.log(max(last_logits.shape[-1], 2))
                gate_value = max(0.0, min(1.0, 1.0 - entropy / log_vocab))

                trace.append(
                    LoopTrace(
                        loop=loop_idx + 1,
                        entropy=round(entropy, 6),
                        gate_value=round(gate_value, 6),
                    )
                )

                logger.debug(
                    "Loop %d: entropy=%.4f  gate=%.4f  threshold=%.4f",
                    loop_idx + 1,
                    entropy,
                    gate_value,
                    self._entropy_threshold,
                )

                # Check convergence: entropy delta < 1% of previous
                if prev_entropy is not None and abs(entropy - prev_entropy) < 0.01:
                    exit_reason = "convergence"
                    break

                # Check exit gate: low entropy means high confidence
                if entropy < self._entropy_threshold:
                    exit_reason = "gate"
                    break

                prev_entropy = entropy

                # Latent recurrence: feed hidden states back through the model.
                # We use the model's forward pass with inputs_embeds instead of
                # input_ids so the hidden representation is iteratively refined.
                outputs = self._model(  # type: ignore[operator]
                    inputs_embeds=hidden_states,
                    output_hidden_states=True,
                    use_cache=False,
                )
                hidden_states = outputs.hidden_states[-1]
                logits = outputs.logits

        # -- Generate final answer using the refined hidden states ----------
        answer = self._generate_from_hidden(
            input_ids=input_ids,
            hidden_states=hidden_states,
            temperature=temperature,
        )

        t_end = time.perf_counter()
        latency_ms = (t_end - t_start) * 1000.0

        # Confidence is the gate value from the last loop
        confidence = trace[-1].gate_value if trace else 0.0

        return ReasonResult(
            answer=answer,
            loops_used=len(trace),
            exit_reason=exit_reason,
            confidence=confidence,
            trace=trace,
            latency_ms=round(latency_ms, 2),
        )

    # -- internal helpers ---------------------------------------------------

    def _build_prompt(self, context: str, question: str) -> str:
        """Construct the instruction prompt from context and question."""
        parts: list[str] = []
        parts.append(
            "You are a helpful reasoning assistant. "
            "Use the provided context to answer the question accurately. "
            "If the context is insufficient, say so honestly.\n"
        )
        if context.strip():
            parts.append(f"### Context\n{context.strip()}\n")
        parts.append(f"### Question\n{question.strip()}\n")
        parts.append("### Answer\n")
        return "\n".join(parts)

    def _tokenize(self, text: str) -> torch.Tensor:
        """Tokenize text and move to the model device."""
        encoded = self._tokenizer(  # type: ignore[misc]
            text,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        )
        return encoded["input_ids"].to(self._device)

    @staticmethod
    def _compute_entropy(logits: torch.Tensor) -> float:
        """Compute Shannon entropy of a logit distribution (last token)."""
        probs = F.softmax(logits.float(), dim=-1)
        log_probs = torch.log(probs + 1e-12)
        entropy = -(probs * log_probs).sum(dim=-1).mean().item()
        # Guard against NaN/Inf from fp16 edge cases
        if math.isnan(entropy) or math.isinf(entropy):
            return 1.0
        return float(entropy)

    def _generate_from_hidden(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        temperature: float,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> str:
        """Generate text auto-regressively from refined hidden states.

        We take the argmax (or sampled) token from the last position of the
        refined logits and then continue generation normally.
        """
        # Get the logits from the refined hidden states
        with torch.no_grad():
            outputs = self._model(  # type: ignore[operator]
                inputs_embeds=hidden_states,
                use_cache=False,
            )
            refined_logits = outputs.logits[:, -1, :]

        # Pick the first token from refined logits
        if temperature <= 0.0:
            next_token = torch.argmax(refined_logits, dim=-1, keepdim=True)
        else:
            scaled = refined_logits / temperature
            probs = F.softmax(scaled, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        # Concatenate with original input and do standard generation
        combined_ids = torch.cat([input_ids, next_token], dim=-1)

        gen_kwargs: dict = {
            "max_new_tokens": max_new_tokens - 1,  # already generated one
            "do_sample": temperature > 0.0,
            "pad_token_id": self._tokenizer.eos_token_id,  # type: ignore[union-attr]
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95

        with torch.no_grad():
            output_ids = self._model.generate(  # type: ignore[union-attr]
                combined_ids,
                **gen_kwargs,
            )

        # Decode only the newly generated tokens
        new_tokens = output_ids[0, input_ids.shape[-1] :]
        answer = self._tokenizer.decode(  # type: ignore[union-attr]
            new_tokens,
            skip_special_tokens=True,
        )
        return answer.strip()


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def create_engine(
    model_name: Optional[str] = None,
    device: str = "auto",
    entropy_threshold: float = DEFAULT_ENTROPY_THRESHOLD,
    preload: bool = False,
) -> OuroEngine:
    """Create an OuroEngine, optionally loading the model immediately.

    Parameters
    ----------
    model_name:
        Full HuggingFace model ID or a short alias ("1.4B", "2.6B").
        Reads the ``MODEL_NAME`` env var when *None*.
    device:
        "auto", "cuda", "cpu", or "mps".
    entropy_threshold:
        Entropy value below which the exit gate triggers.
    preload:
        If True, call ``engine.load()`` before returning.
    """
    if model_name is None:
        model_name = os.environ.get("MODEL_NAME", "ByteDance-Seed/Ouro-1.4B")

    # Allow short aliases
    if model_name in OURO_MODEL_MAP:
        model_name = OURO_MODEL_MAP[model_name]

    engine = OuroEngine(
        model_name=model_name,
        device=device,
        entropy_threshold=entropy_threshold,
    )
    if preload:
        engine.load()

    return engine
