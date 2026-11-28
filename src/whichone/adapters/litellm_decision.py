"""LiteLLM-backed vision DecisionModelAdapter (`[decision]` optional extra).

Supports two explicit modes behind the same provider-neutral DecisionModelAdapter protocol:
  1. `mode="systemone"`: Native typed-choice decision-model API via `litellm.systemone(...)`
     (e.g. `openrouter/typesafe/jev-1.14` or any compatible provider), returning calibrated
     choice probabilities and auxiliary `any_match_noul` (`calibrated=True`).
  2. `mode="vlm_structured"`: Structured JSON completion via `litellm.completion(...)` for any
     general-purpose vision LLM (Gemini, GPT-4.1, Claude, Qwen-VL, etc.). Marks
     `calibrated=False` explicitly so fail-closed policies can distinguish self-reported
     confidence from calibrated choice probabilities.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..protocols import DecisionResult


def load_env_key(env_var: str, env_file: Path | None = None) -> str | None:
    val = os.environ.get(env_var, "").strip()
    if val:
        return val
    if env_file is not None and env_file.is_file():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == env_var:
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    return None


def _build_systemone_state(
    query_image: dict[str, Any],
    candidates: list[tuple[str, list[dict[str, Any]]]],
    query_context: str | None = None,
) -> list[Any]:
    state: list[Any] = [
        "Task: Open-set physical-object re-identification. Compare the New Observation "
        "against the previously seen Historical Entities below (each entity may have multiple "
        "historical views). Decide which Historical Entity shows the exact same physical object, "
        "or choose none if the New Observation is a different object not among those entities."
    ]
    if query_context:
        state.append(query_context)
    state.append("New Observation (newly appearing episode to classify):")
    state.append({"type": "image_url", "image_url": {"url": query_image["data_url"]}})
    for slot_label, views in candidates:
        for vi, view in enumerate(views, 1):
            state.append(f"{slot_label} — historical view {vi} of {len(views)}:")
            state.append({"type": "image_url", "image_url": {"url": view["data_url"]}})
    return state


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


@dataclass
class LiteLLMDecisionAdapter:
    """Provider-neutral LiteLLM adapter for native decision models and structured VLMs."""

    model: str
    mode: str = "systemone"  # "systemone" | "vlm_structured"
    api_key: str | None = None
    api_base: str | None = None
    env_var: str = "OPENROUTER_API_KEY"
    env_file: Path | None = None
    timeout_s: float = 60.0
    temperature: float = 0.0
    max_tokens: int = 512

    def _resolve_key(self) -> str:
        key = self.api_key or load_env_key(self.env_var, self.env_file)
        if not key:
            raise RuntimeError(
                f"API key not provided and {self.env_var} not found in env or {self.env_file}."
            )
        return key

    def decide(
        self,
        *,
        query_image: dict[str, Any],
        candidates: list[tuple[str, list[dict[str, Any]]]],
        questions: dict[str, Any],
        query_context: str | None = None,
    ) -> DecisionResult:
        if self.mode == "systemone":
            return self._decide_systemone(query_image, candidates, questions, query_context)
        if self.mode == "vlm_structured":
            return self._decide_vlm_structured(query_image, candidates, questions, query_context)
        raise ValueError(f"Unsupported LiteLLMDecisionAdapter mode: {self.mode!r}")

    def _decide_systemone(
        self,
        query_image: dict[str, Any],
        candidates: list[tuple[str, list[dict[str, Any]]]],
        questions: dict[str, Any],
        query_context: str | None,
    ) -> DecisionResult:
        import litellm

        api_key = self._resolve_key()
        state = _build_systemone_state(query_image, candidates, query_context)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "state": state,
            "questions": questions,
            "api_key": api_key,
            "drop_params": False,
            "timeout": self.timeout_s,
        }
        if self.api_base is not None:
            kwargs["api_base"] = self.api_base

        t0 = time.perf_counter()
        resp = litellm.systemone(**kwargs)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        d = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)

        usage = d.get("usage") or {}
        cost_usd = usage.get("cost")
        if cost_usd is None and isinstance(d.get("_hidden_params"), dict):
            cost_usd = d["_hidden_params"].get("response_cost")

        decs = d.get("answers") or d.get("decisions") or {}
        id_dec = decs.get("matched_entity") or decs.get("identity") or {}
        probs = {str(k): float(v) for k, v in (id_dec.get("probabilities") or {}).items()}
        if not probs:
            raise RuntimeError(
                f"Unexpected systemone response schema (missing probabilities): {list(decs.keys())}"
            )
        choice = str(id_dec.get("choice") or id_dec.get("value") or "none")
        choice_conf = float(id_dec.get("confidence", probs.get(choice, 0.0)))

        any_match_noul: float | None = None
        any_dec = decs.get("any_match") or {}
        if isinstance(any_dec, dict):
            if any_dec.get("noul") is not None:
                any_match_noul = float(any_dec["noul"])
            elif any_dec.get("probability") is not None:
                any_match_noul = float(any_dec["probability"])

        return DecisionResult(
            choice=choice,
            probabilities=probs,
            choice_confidence=choice_conf,
            any_match_noul=any_match_noul,
            calibrated=True,
            request_format="litellm_systemone_v1",
            requested_model=self.model,
            returned_model=d.get("model"),
            returned_provider=d.get("provider"),
            adapter_version=f"litellm:{importlib.metadata.version('litellm')}",
            latency_ms=latency_ms,
            input_tokens=usage.get("prompt_tokens") or usage.get("input_tokens"),
            output_tokens=usage.get("completion_tokens") or usage.get("output_tokens"),
            cost_usd=float(cost_usd) if cost_usd is not None else None,
        )

    def _decide_vlm_structured(
        self,
        query_image: dict[str, Any],
        candidates: list[tuple[str, list[dict[str, Any]]]],
        questions: dict[str, Any],
        query_context: str | None,
    ) -> DecisionResult:
        import litellm

        api_key = self._resolve_key()
        valid_choices = [f"entity_{i}" for i in range(1, len(candidates) + 1)] + ["none"]
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "You are performing open-set physical-object re-identification.\n"
                    "Compare the NEW OBSERVATION against each HISTORICAL ENTITY below.\n"
                    f"Valid choices: {valid_choices}.\n"
                    "Choose 'none' if the new observation is a different physical object not "
                    "matching any historical entity. If visual evidence is ambiguous or heavily "
                    "reflect uncertainty via lower probabilities across plausible choices.\n"
                    "Respond ONLY with a valid JSON object matching this exact schema:\n"
                    "{\n"
                    '  "choice": "<one of the valid choices>",\n'
                    '  "probabilities": {"entity_1": 0.0, ..., "none": 0.0},\n'
                    '  "any_match_prob": 0.0,\n'
                    '  "reason": "<brief visual justification>"\n'
                    "}\n"
                    "Ensure probabilities cover every valid choice and sum to 1.0."
                ),
            }
        ]
        if query_context:
            content.append({"type": "text", "text": query_context})
        content.append({"type": "text", "text": "NEW OBSERVATION (query crop):"})
        content.append({"type": "image_url", "image_url": {"url": query_image["data_url"]}})
        for idx, (slot_label, views) in enumerate(candidates, 1):
            for vi, view in enumerate(views, 1):
                content.append(
                    {
                        "type": "text",
                        "text": f"entity_{idx} ({slot_label}) — view {vi} of {len(views)}:",
                    }
                )
                content.append({"type": "image_url", "image_url": {"url": view["data_url"]}})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "api_key": api_key,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout_s,
            "response_format": {"type": "json_object"},
        }
        if self.api_base is not None:
            kwargs["api_base"] = self.api_base

        t0 = time.perf_counter()
        resp = litellm.completion(**kwargs)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        d = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)

        msg_text = str(d["choices"][0]["message"]["content"] or "")
        parsed = _extract_json_object(msg_text)
        choice = str(parsed.get("choice") or "none").strip()
        raw_probs = parsed.get("probabilities") or {}
        probs: dict[str, float] = {}
        for k in valid_choices:
            probs[k] = max(0.0, float(raw_probs.get(k, 0.0)))
        total_p = sum(probs.values())
        if total_p > 0:
            probs = {k: round(v / total_p, 6) for k, v in probs.items()}
        elif choice in valid_choices:
            probs[choice] = 1.0
        else:
            probs["none"] = 1.0

        usage = d.get("usage") or {}
        cost_usd = usage.get("cost")
        if cost_usd is None and isinstance(d.get("_hidden_params"), dict):
            cost_usd = d["_hidden_params"].get("response_cost")
        if cost_usd is None:
            try:
                cost_usd = float(litellm.completion_cost(completion_response=resp))
            except Exception:
                cost_usd = None

        any_prob = parsed.get("any_match_prob")
        return DecisionResult(
            choice=choice,
            probabilities=probs,
            choice_confidence=probs.get(choice, 0.0),
            any_match_noul=float(any_prob)
            if any_prob is not None
            else round(1.0 - probs.get("none", 0.0), 6),
            calibrated=False,
            request_format="litellm_vlm_structured_v1",
            requested_model=self.model,
            returned_model=d.get("model"),
            returned_provider=d.get("provider"),
            adapter_version=f"litellm:{importlib.metadata.version('litellm')}",
            latency_ms=latency_ms,
            input_tokens=usage.get("prompt_tokens") or usage.get("input_tokens"),
            output_tokens=usage.get("completion_tokens") or usage.get("output_tokens"),
            cost_usd=float(cost_usd) if cost_usd is not None else None,
            raw_metadata={"reason": parsed.get("reason")},
        )
