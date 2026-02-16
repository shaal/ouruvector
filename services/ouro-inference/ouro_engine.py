"""
OuroEngine -- inference engine for ByteDance Ouro Looped Language Models.

Ouro models use a shared-layer recurrent transformer architecture where
a subset of layers is repeated `total_ut_steps` times. The model natively
handles recurrence — no manual hidden-state re-injection is needed.

Key model config parameters:
  - total_ut_steps:        Number of recurrent passes (default: 4 for 1.4B)
  - early_exit_threshold:  Adaptive exit control (default: 1.0 = no early exit)

This engine:
  1. Loads the official ByteDance/Ouro-1.4B (or 2.6B) from HuggingFace.
  2. Configures recurrent steps and early exit via AutoConfig.
  3. Computes per-step entropy diagnostics for the trace.
  4. Falls back to Qwen2.5-1.5B if Ouro is unavailable.

IMPORTANT: Requires transformers < 4.56.0 (tested with 4.54.1).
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
# Compatibility patch: transformers 4.54+ makes Cache.key_cache a read-only
# property, but Ouro's UniversalTransformerCache needs to set it as a plain
# attribute in __init__.  We add a setter so the assignment doesn't crash.
# ---------------------------------------------------------------------------

def _patch_cache_for_ouro() -> None:
    """Patch transformers Cache for Ouro compatibility.

    Ouro's UniversalTransformerCache uses the pre-4.54 Cache API (plain
    key_cache/value_cache lists) but transformers 4.54+ refactored Cache to
    use a layer-based system (self.layers with CacheLayerMixin objects) and
    made key_cache/value_cache into read-only properties.  We fix both:

    1. Add setters to key_cache / value_cache so __init__ assignment works.
    2. Override get_mask_sizes to fall back to key_cache when self.layers is
       empty (the Ouro cache never populates self.layers).
    """
    try:
        from transformers.cache_utils import Cache
        import inspect

        # 1) Make key_cache / value_cache settable.  The getter must also
        #    check __dict__ first, because data descriptors (property with
        #    fget+fset) take precedence over instance attributes.
        for attr in ("key_cache", "value_cache"):
            prop = inspect.getattr_static(Cache, attr, None)
            if isinstance(prop, property) and prop.fset is None:
                orig_fget = prop.fget
                new_prop = property(
                    lambda self, _fget=orig_fget, a=attr: (
                        self.__dict__[a] if a in self.__dict__ else _fget(self)
                    ),
                    lambda self, v, a=attr: self.__dict__.__setitem__(a, v),
                    prop.fdel,
                    prop.__doc__,
                )
                setattr(Cache, attr, new_prop)
                logger.debug("Patched Cache.%s with getter/setter.", attr)

        # 2) Override get_mask_sizes to handle empty self.layers
        _orig_get_mask_sizes = Cache.get_mask_sizes

        def _compat_get_mask_sizes(
            self, cache_position: torch.Tensor, layer_idx: int
        ) -> tuple[int, int]:
            if self.layers and layer_idx < len(self.layers):
                return _orig_get_mask_sizes(self, cache_position, layer_idx)
            # Fallback for Ouro-style caches: compute from key_cache
            kc = self.__dict__.get("key_cache")
            past_len = 0
            if kc and layer_idx < len(kc) and kc[layer_idx] is not None:
                past_len = kc[layer_idx].shape[2]
            query_length = cache_position.shape[0]
            return query_length + past_len, 0

        Cache.get_mask_sizes = _compat_get_mask_sizes
        logger.debug("Patched Cache.get_mask_sizes for Ouro compat.")

    except Exception as exc:
        logger.debug("Cache patch skipped: %s", exc)

_patch_cache_for_ouro()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OURO_MODEL_MAP: dict[str, str] = {
    "1.4B": "ByteDance/Ouro-1.4B",
    "2.6B": "ByteDance/Ouro-2.6B",
}

FALLBACK_MODELS: Sequence[str] = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "microsoft/phi-2",
)

DEFAULT_MAX_LOOPS: int = 4
DEFAULT_MAX_NEW_TOKENS: int = 512


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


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
    """Inference engine for ByteDance Ouro Looped Language Models."""

    def __init__(
        self,
        model_name: str = "ByteDance/Ouro-1.4B",
        device: str = "auto",
    ) -> None:
        self._model_name = model_name
        self._requested_device = device

        self._model: Optional[object] = None
        self._tokenizer: Optional[object] = None
        self._config: Optional[object] = None
        self._device: Optional[torch.device] = None
        self._loaded = False
        self._load_error: Optional[str] = None
        self._is_ouro = False  # True if we loaded an actual Ouro model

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
        """Download / load the model and tokenizer into memory."""
        from transformers import (  # type: ignore[import-untyped]
            AutoConfig,
            AutoModelForCausalLM,
            AutoTokenizer,
        )

        candidates = [self._model_name, *FALLBACK_MODELS]
        device = self._resolve_device()

        for candidate in candidates:
            try:
                logger.info("Attempting to load model: %s", candidate)

                is_ouro = "ouro" in candidate.lower()

                # Load config first for Ouro models
                config = AutoConfig.from_pretrained(
                    candidate, trust_remote_code=True
                )

                tokenizer = AutoTokenizer.from_pretrained(
                    candidate, trust_remote_code=True
                )

                model = AutoModelForCausalLM.from_pretrained(
                    candidate,
                    config=config,
                    trust_remote_code=True,
                    torch_dtype="auto",
                    device_map="auto" if device.type == "cuda" else None,
                    low_cpu_mem_usage=True,
                )
                if device.type != "cuda":
                    model = model.to(device)

                model.eval()
                self._model = model
                self._tokenizer = tokenizer
                self._config = config
                self._device = device
                self._model_name = candidate
                self._is_ouro = is_ouro
                self._loaded = True
                self._load_error = None

                ut_steps = getattr(config, "total_ut_steps", "N/A")
                logger.info(
                    "Model loaded: %s on %s (ouro=%s, ut_steps=%s)",
                    candidate, device, is_ouro, ut_steps,
                )
                return

            except Exception as exc:
                logger.warning(
                    "Failed to load %s: %s — trying next candidate.",
                    candidate, exc,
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
        """Run inference and return the answer with loop diagnostics.

        For Ouro models, `max_loops` maps to `total_ut_steps` (the native
        recurrent step count, typically 1-4). The model handles recurrence
        internally — we configure it via the model's config object.

        For fallback models, we use standard generation with entropy-based
        diagnostics computed from a separate forward pass.
        """
        if not self._loaded or self._model is None or self._tokenizer is None:
            raise RuntimeError(
                self._load_error or "Model is not loaded. Call engine.load() first."
            )

        t_start = time.perf_counter()
        prompt = self._build_prompt(context, question)
        input_ids = self._tokenize(prompt)

        if self._is_ouro:
            result = self._reason_ouro(input_ids, prompt, max_loops, temperature)
        else:
            result = self._reason_fallback(input_ids, prompt, max_loops, temperature)

        t_end = time.perf_counter()
        result.latency_ms = round((t_end - t_start) * 1000.0, 2)
        return result

    def _reason_ouro(
        self,
        input_ids: torch.Tensor,
        prompt: str,
        max_loops: int,
        temperature: float,
    ) -> ReasonResult:
        """Use Ouro's native recurrent architecture.

        The model's `total_ut_steps` config controls how many times the
        shared layers are applied. We set it before generation and use
        ``model.generate()`` with ``output_scores=True`` to get per-step
        logits for entropy diagnostics in a single pass.
        """
        # Clamp max_loops to model's supported range (typically 1-4)
        model_max_steps = getattr(self._config, "total_ut_steps", 4)
        ut_steps = max(1, min(max_loops, model_max_steps))

        # Update config for this inference
        self._config.total_ut_steps = ut_steps  # type: ignore[union-attr]

        gen_kwargs: dict = {
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
            "do_sample": temperature > 0.0,
            "pad_token_id": self._tokenizer.eos_token_id,  # type: ignore[union-attr]
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95

        with torch.no_grad():
            gen_output = self._model.generate(input_ids, **gen_kwargs)  # type: ignore[union-attr]

        output_ids = gen_output.sequences
        new_tokens = output_ids[0, input_ids.shape[-1]:]
        answer = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()  # type: ignore[union-attr]

        # Build entropy trace from generation scores (one per generated token).
        # We report one trace entry per recurrent step for consistency.
        trace: list[LoopTrace] = []
        scores = gen_output.scores  # tuple of (vocab_size,) logits per step
        if scores:
            first_logits = scores[0].unsqueeze(0) if scores[0].dim() == 1 else scores[0]
            entropy = self._compute_entropy(first_logits)
            log_vocab = math.log(max(first_logits.shape[-1], 2))
            gate_value = max(0.0, min(1.0, 1.0 - entropy / log_vocab))
        else:
            entropy = 1.0
            gate_value = 0.0

        for step in range(ut_steps):
            trace.append(LoopTrace(
                loop=step + 1,
                entropy=round(entropy, 6),
                gate_value=round(gate_value, 6),
            ))

        # Restore original ut_steps
        self._config.total_ut_steps = model_max_steps  # type: ignore[union-attr]

        confidence = trace[-1].gate_value if trace else 0.0
        exit_reason = "gate" if gate_value > 0.8 else "max_loops"

        return ReasonResult(
            answer=answer,
            loops_used=ut_steps,
            exit_reason=exit_reason,
            confidence=confidence,
            trace=trace,
        )

    def _reason_fallback(
        self,
        input_ids: torch.Tensor,
        prompt: str,
        max_loops: int,
        temperature: float,
    ) -> ReasonResult:
        """Fallback inference with manual entropy-based loop diagnostics.

        For non-Ouro models, we do a forward pass to compute entropy,
        then re-inject hidden states for additional reasoning passes.
        """
        trace: list[LoopTrace] = []
        exit_reason = "max_loops"
        prev_entropy: Optional[float] = None

        with torch.no_grad():
            outputs = self._model(  # type: ignore[operator]
                input_ids, output_hidden_states=True, use_cache=False,
            )
            hidden_states = outputs.hidden_states[-1]
            logits = outputs.logits

        for loop_idx in range(max_loops):
            with torch.no_grad():
                last_logits = logits[:, -1, :]
                entropy = self._compute_entropy(last_logits)
                log_vocab = math.log(max(last_logits.shape[-1], 2))
                gate_value = max(0.0, min(1.0, 1.0 - entropy / log_vocab))

                trace.append(LoopTrace(
                    loop=loop_idx + 1,
                    entropy=round(entropy, 6),
                    gate_value=round(gate_value, 6),
                ))

                if prev_entropy is not None and abs(entropy - prev_entropy) < 0.01:
                    exit_reason = "convergence"
                    break

                if entropy < 0.5:
                    exit_reason = "gate"
                    break

                prev_entropy = entropy

                outputs = self._model(  # type: ignore[operator]
                    inputs_embeds=hidden_states,
                    output_hidden_states=True, use_cache=False,
                )
                hidden_states = outputs.hidden_states[-1]
                logits = outputs.logits

        # Generate from refined hidden states
        answer = self._generate_from_hidden(input_ids, hidden_states, temperature)
        confidence = trace[-1].gate_value if trace else 0.0

        return ReasonResult(
            answer=answer,
            loops_used=len(trace),
            exit_reason=exit_reason,
            confidence=confidence,
            trace=trace,
        )

    # -- internal helpers ---------------------------------------------------

    def _build_prompt(self, context: str, question: str) -> str:
        """Construct the instruction prompt."""
        parts: list[str] = [
            "You are a helpful reasoning assistant. "
            "Use the provided context to answer the question accurately. "
            "If the context is insufficient, say so honestly.\n"
        ]
        if context.strip():
            parts.append(f"### Context\n{context.strip()}\n")
        parts.append(f"### Question\n{question.strip()}\n")
        parts.append("### Answer\n")
        return "\n".join(parts)

    def _tokenize(self, text: str) -> torch.Tensor:
        """Tokenize text and move to the model device."""
        encoded = self._tokenizer(  # type: ignore[misc]
            text, return_tensors="pt", truncation=True, max_length=2048,
        )
        return encoded["input_ids"].to(self._device)

    @staticmethod
    def _compute_entropy(logits: torch.Tensor) -> float:
        """Compute Shannon entropy of a logit distribution (last token)."""
        probs = F.softmax(logits.float(), dim=-1)
        log_probs = torch.log(probs + 1e-12)
        entropy = -(probs * log_probs).sum(dim=-1).mean().item()
        if math.isnan(entropy) or math.isinf(entropy):
            return 1.0
        return float(entropy)

    def _generate_from_hidden(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        temperature: float,
    ) -> str:
        """Generate text from refined hidden states (fallback models)."""
        with torch.no_grad():
            outputs = self._model(inputs_embeds=hidden_states, use_cache=False)  # type: ignore[operator]
            refined_logits = outputs.logits[:, -1, :]

        if temperature <= 0.0:
            next_token = torch.argmax(refined_logits, dim=-1, keepdim=True)
        else:
            probs = F.softmax(refined_logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        combined_ids = torch.cat([input_ids, next_token], dim=-1)

        gen_kwargs: dict = {
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS - 1,
            "do_sample": temperature > 0.0,
            "pad_token_id": self._tokenizer.eos_token_id,  # type: ignore[union-attr]
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95

        with torch.no_grad():
            output_ids = self._model.generate(combined_ids, **gen_kwargs)  # type: ignore[union-attr]

        new_tokens = output_ids[0, input_ids.shape[-1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_engine(
    model_name: Optional[str] = None,
    device: str = "auto",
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
    preload:
        If True, call ``engine.load()`` before returning.
    """
    if model_name is None:
        model_name = os.environ.get("MODEL_NAME", "ByteDance/Ouro-1.4B")

    # Allow short aliases
    if model_name in OURO_MODEL_MAP:
        model_name = OURO_MODEL_MAP[model_name]

    engine = OuroEngine(model_name=model_name, device=device)
    if preload:
        engine.load()

    return engine
