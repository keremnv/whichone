"""Core protocols, data classes, policy config, and default exhaustive SQL retriever."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class PolicyConfig:
    """Fail-closed decision policy for episode-to-entity linking."""

    min_prob: float = 0.60
    min_margin: float = 0.15
    require_calibrated: bool = False
    require_choice_argmax: bool = True


@dataclass
class DecisionResult:
    """Provider-neutral output from any DecisionModelAdapter."""

    choice: str
    probabilities: dict[str, float]
    choice_confidence: float | None = None
    any_match_noul: float | None = None
    calibrated: bool = True
    request_format: str = "decision_v1"
    requested_model: str = "unknown"
    returned_model: str | None = None
    returned_provider: str | None = None
    adapter_version: str | None = None
    latency_ms: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class PerceptionAdapter(Protocol):
    """Any local or remote detector/tracker emitting standard Layer 1 records JSON."""

    def run(
        self,
        media_path: Path,
        *,
        prompt: str | None = None,
        conf: float = 0.25,
        out_records_json: Path | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]: ...


@runtime_checkable
class DecisionModelAdapter(Protocol):
    """Any visual/multimodal decision model answering an open-set identity question."""

    def decide(
        self,
        *,
        query_image: dict[str, Any],
        candidates: list[tuple[str, list[dict[str, Any]]]],
        questions: dict[str, Any],
        query_context: str | None = None,
    ) -> DecisionResult: ...


@runtime_checkable
class CandidateRetriever(Protocol):
    """Selects trusted historical candidate entities to supply to a DecisionModelAdapter."""

    def retrieve(
        self,
        conn: sqlite3.Connection,
        *,
        query_episode_id: str,
        gallery: list[dict[str, Any]],
        max_candidates: int | None = None,
        class_filter: str | None = None,
    ) -> list[dict[str, Any]]: ...


class ExhaustiveSQLRetriever:
    """Default zero-dependency retriever returning all causal trusted candidates.

    Optionally narrows by dominant class_name when class_filter is provided, and
    slices to max_candidates if requested (ordered by entity_id for determinism).
    """

    def retrieve(
        self,
        conn: sqlite3.Connection,
        *,
        query_episode_id: str,
        gallery: list[dict[str, Any]],
        max_candidates: int | None = None,
        class_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        filtered = list(gallery)
        if class_filter:
            cf = class_filter.strip().lower()
            matched = [
                cand
                for cand in filtered
                if any(
                    str(o.get("class_name") or "").strip().lower() == cf
                    for o in cand.get("all_past_obs") or []
                )
            ]
            if matched:
                filtered = matched
        if max_candidates is not None and max_candidates > 0:
            filtered = filtered[:max_candidates]
        return filtered
