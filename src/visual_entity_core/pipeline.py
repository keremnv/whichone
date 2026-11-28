"""High-level ingestion and fail-closed episode classification pipelines."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .episodes import build_trusted_episode_gallery, derive_episodes_for_run
from .inspect_obs import encode_letterbox_data_url, load_crop_image
from .protocols import (
    CandidateRetriever,
    DecisionModelAdapter,
    DecisionResult,
    ExhaustiveSQLRetriever,
    PerceptionAdapter,
    PolicyConfig,
)
from .store import import_records, next_entity_id, utc_now


def build_identity_questions(n_entities: int) -> dict[str, Any]:
    """Build standard typed open-set identity matching questions for 1..K entities + none."""
    criteria = {
        f"entity_{i}": (
            f"The New Observation shows the exact same physical object as Historical Entity {i}."
        )
        for i in range(1, n_entities + 1)
    }
    criteria["none"] = (
        "The New Observation is a different physical object not matching any Historical Entity."
    )
    return {
        "matched_entity": {
            "type": "choice",
            "instructions": (
                "Which Historical Entity shows the exact same physical object as the New "
                "Observation, or choose none if none of the Historical Entities matches?"
            ),
            "criteria": criteria,
        },
        "any_match": {
            "type": "noul",
            "instructions": (
                "Does the New Observation show the exact same physical object as one of the "
                "Historical Entities?"
            ),
        },
    }


def ingest_from_adapter(
    conn: sqlite3.Connection,
    *,
    adapter: PerceptionAdapter,
    media_path: Path,
    out_records_json: Path,
    prompt: str | None = None,
    conf: float = 0.25,
    derive_episodes: bool = True,
    gap_seconds: float = 1.5,
    **adapter_kwargs: Any,
) -> dict[str, Any]:
    """Run a PerceptionAdapter, persist records JSON, import to SQLite, and derive episodes."""
    records = adapter.run(
        media_path,
        prompt=prompt,
        conf=conf,
        out_records_json=out_records_json,
        **adapter_kwargs,
    )
    imp = import_records(
        conn,
        records,
        source_json_path=out_records_json,
        media_path=media_path,
    )
    ep_res = None
    if derive_episodes:
        ep_res = derive_episodes_for_run(conn, run_id=int(imp["run_id"]), gap_seconds=gap_seconds)
    return {"import": imp, "episodes": ep_res}


def decide_episode(
    conn: sqlite3.Connection,
    *,
    episode_id: str,
    decision_adapter: DecisionModelAdapter,
    retriever: CandidateRetriever | None = None,
    max_views: int = 2,
    max_candidates: int | None = None,
    class_filter: str | None = None,
    with_context: bool = False,
) -> dict[str, Any]:
    """Build the causal trusted gallery for an episode and ask the decision model once.

    Pure with respect to Layer 2: writes nothing. Raises ValueError when no trusted causal
    candidates exist. The returned dict is consumed by a policy gate and `record_judgment`.
    """
    eff_retriever = retriever or ExhaustiveSQLRetriever()

    q_info, raw_gallery = build_trusted_episode_gallery(
        conn, query_episode_id=episode_id, max_views=max_views
    )
    gallery = eff_retriever.retrieve(
        conn,
        query_episode_id=episode_id,
        gallery=raw_gallery,
        max_candidates=max_candidates,
        class_filter=class_filter,
    )
    if not gallery:
        raise ValueError(
            f"No trusted (status='accepted') causal historical episodes predate {episode_id}."
        )

    q_obs = q_info["representative_obs"]
    prompt_ctx: dict[str, Any] | None = None
    query_ctx_text: str | None = None
    candidate_labels: dict[str, str] = {}
    if with_context:
        ctx_entries: dict[str, Any] = {}
        for si, cand in enumerate(gallery, 1):
            last_o = cand["all_past_obs"][-1]
            gap_s = round((q_obs["timestamp_s"] or 0.0) - (last_o["timestamp_s"] or 0.0), 3)
            ctx_entries[f"entity_{si}"] = {
                "last_episode_id": last_o["episode_id"],
                "last_seen_s": last_o["timestamp_s"],
                "gap_s": gap_s,
                "last_zone": last_o["zone"],
                "last_center_norm": last_o["center_norm"],
                "prior_obs_count": len(cand["all_past_obs"]),
            }
            candidate_labels[f"entity_{si}"] = (
                f"Historical Entity {si} "
                f"[last_seen={last_o['timestamp_s']}, gap={gap_s}s, "
                f"zone={last_o['zone']}, center={last_o['center_norm']}]"
            )
        prompt_ctx = {
            "query": {
                "episode_id": episode_id,
                "timestamp_s": q_obs["timestamp_s"],
                "zone": q_obs["zone"],
                "center_norm": q_obs["center_norm"],
            },
            "candidates": ctx_entries,
        }
        query_ctx_text = (
            f"Query context: observed_t={q_obs['timestamp_s']}s, "
            f"zone={q_obs['zone']}, center={q_obs['center_norm']}."
        )

    return _judge_gallery(
        q_info,
        q_obs,
        gallery,
        decision_adapter,
        query_context=query_ctx_text,
        prompt_context=prompt_ctx,
        candidate_labels=candidate_labels,
    )


def _judge_gallery(
    q_info: dict[str, Any],
    q_obs: dict[str, Any],
    gallery: list[dict[str, Any]],
    decision_adapter: DecisionModelAdapter,
    *,
    query_context: str | None = None,
    prompt_context: dict[str, Any] | None = None,
    candidate_labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Encode the selected observations and score one decision without writing to SQLite."""
    questions = build_identity_questions(len(gallery))
    slot_map: dict[str, dict[str, Any]] = {}
    cand_ep_map: dict[str, dict[str, Any]] = {}
    q_crop, _ = load_crop_image(q_obs)
    q_encoded = encode_letterbox_data_url(q_crop)
    cand_inputs: list[tuple[str, list[dict[str, Any]]]] = []
    image_hashes: dict[str, Any] = {"query": q_encoded["sha256"]}
    for si, cand in enumerate(gallery, 1):
        slot_key = f"entity_{si}"
        slot_map[slot_key] = {
            "entity_id": cand["entity_id"],
            "obs_ids": [o["obs_id"] for o in cand["selected_obs"]],
            "frames": [o["frame_index"] for o in cand["selected_obs"]],
        }
        cand_ep_map[slot_key] = {**slot_map[slot_key], "episode_ids": cand["episode_ids"]}
        label = (candidate_labels or {}).get(slot_key, f"Historical Entity {si}")
        encoded_views = []
        for o in cand["selected_obs"]:
            cim, _ = load_crop_image(o)
            encoded_views.append(encode_letterbox_data_url(cim))
        image_hashes[slot_key] = [view["sha256"] for view in encoded_views]
        cand_inputs.append((label, encoded_views))

    decision = decision_adapter.decide(
        query_image=q_encoded,
        candidates=cand_inputs,
        questions=questions,
        query_context=query_context,
    )

    probs = {str(k): float(v) for k, v in (decision.probabilities or {}).items()}
    if not probs:
        raise RuntimeError("DecisionModelAdapter returned empty probabilities.")
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_slot, top_prob = ranked[0]
    second_prob = ranked[1][1] if len(ranked) >= 2 else 0.0
    choice = str(decision.choice)
    return {
        "episode_id": q_info["episode_id"],
        "q_info": q_info,
        "q_obs": q_obs,
        "questions": questions,
        "slot_map": slot_map,
        "cand_ep_map": cand_ep_map,
        "prompt_ctx": prompt_context,
        "decision": decision,
        "probs": probs,
        "top_slot": top_slot,
        "top_prob": top_prob,
        "margin": top_prob - second_prob,
        "choice": choice,
        "chosen_prob": probs.get(choice, 0.0),
        "choice_is_argmax": choice == top_slot,
        "image_sha256": image_hashes,
    }


def passes_gate(
    d: dict[str, Any],
    *,
    min_prob: float,
    min_margin: float,
    require_calibrated: bool,
    require_choice_argmax: bool,
) -> bool:
    """Fail-closed threshold gate over a `decide_episode` result."""
    return (
        (d["choice_is_argmax"] or not require_choice_argmax)
        and (d["decision"].calibrated or not require_calibrated)
        and d["chosen_prob"] >= min_prob
        and d["margin"] >= min_margin
    )


def record_judgment(
    conn: sqlite3.Connection,
    d: dict[str, Any],
    *,
    policy_outcome: str,
    chosen_entity_id: str | None,
    episode_link_id: int | None,
    now: str,
) -> int:
    """Persist the raw decision and its episode context; returns judgment_id."""
    decision: DecisionResult = d["decision"]
    with conn:
        jcur = conn.execute(
            """
            INSERT INTO identity_judgments (
                query_track_pk, query_obs_ids_json, candidate_entities_json,
                request_format, requested_model, returned_model, returned_provider,
                adapter_version, choice, chosen_entity_id, probabilities_json,
                choice_confidence, any_match_noul, calibrated, policy_outcome,
                latency_ms, input_tokens, output_tokens, cost_usd, created_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                d["q_info"]["track_pk"],
                json.dumps([d["q_obs"]["obs_id"]]),
                json.dumps(d["slot_map"]),
                decision.request_format,
                decision.requested_model,
                decision.returned_model,
                decision.returned_provider,
                decision.adapter_version,
                d["choice"],
                chosen_entity_id,
                json.dumps(d["probs"]),
                decision.choice_confidence,
                decision.any_match_noul,
                1 if decision.calibrated else 0,
                policy_outcome,
                decision.latency_ms,
                decision.input_tokens,
                decision.output_tokens,
                decision.cost_usd,
                now,
            ),
        )
        judgment_id = int(jcur.lastrowid)
        conn.execute(
            """
            INSERT INTO judgment_episode_context (
                judgment_id, query_episode_id, episode_link_id,
                candidate_episodes_json, questions_json, prompt_context_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                judgment_id,
                d["episode_id"],
                episode_link_id,
                json.dumps(d["cand_ep_map"]),
                json.dumps(d["questions"]),
                json.dumps(d["prompt_ctx"]) if d["prompt_ctx"] is not None else None,
            ),
        )
    return judgment_id


def classify_episode(
    conn: sqlite3.Connection,
    *,
    episode_id: str,
    decision_adapter: DecisionModelAdapter,
    retriever: CandidateRetriever | None = None,
    policy: PolicyConfig | None = None,
    max_views: int = 2,
    max_candidates: int | None = None,
    class_filter: str | None = None,
    with_context: bool = False,
) -> dict[str, Any]:
    """Classify an episode against trusted causal history using a fail-closed policy gate.

    Always writes proposals with status='proposed' (never silently auto-accepted) and
    preserves distinct raw model outputs (choice, probabilities, choice_confidence,
    any_match_noul, calibrated) in identity_judgments.
    """
    eff_policy = policy or PolicyConfig()
    d = decide_episode(
        conn,
        episode_id=episode_id,
        decision_adapter=decision_adapter,
        retriever=retriever,
        max_views=max_views,
        max_candidates=max_candidates,
        class_filter=class_filter,
        with_context=with_context,
    )
    decision: DecisionResult = d["decision"]
    choice = d["choice"]
    chosen_prob = d["chosen_prob"]
    margin = d["margin"]
    slot_map = d["slot_map"]
    q_info = d["q_info"]
    gate_ok = passes_gate(
        d,
        min_prob=eff_policy.min_prob,
        min_margin=eff_policy.min_margin,
        require_calibrated=eff_policy.require_calibrated,
        require_choice_argmax=eff_policy.require_choice_argmax,
    )

    chosen_entity_id: str | None = None
    ep_link_id: int | None = None
    now = utc_now()

    if gate_ok and choice in slot_map:
        policy_outcome = "proposed_link"
        chosen_entity_id = slot_map[choice]["entity_id"]
        with conn:
            cur = conn.execute(
                """
                INSERT INTO entity_episode_links (
                    entity_id, episode_id, status, confidence, source, reason, created_utc
                ) VALUES (?, ?, 'proposed', ?, 'decision_model', ?, ?)
                """,
                (
                    chosen_entity_id,
                    episode_id,
                    chosen_prob,
                    f"Proposed by {decision.returned_model or decision.requested_model} "
                    f"({decision.request_format}): choice={choice} p={chosen_prob:.3f} "
                    f"margin={margin:.3f}",
                    now,
                ),
            )
            ep_link_id = int(cur.lastrowid)
    elif gate_ok and choice == "none":
        policy_outcome = "new_entity_proposed"
        with conn:
            new_eid = next_entity_id(conn, "ent_prop")
            conn.execute(
                "INSERT INTO entities (entity_id, label, notes, created_utc) VALUES (?, ?, ?, ?)",
                (
                    new_eid,
                    f"{q_info['prompt'] or 'object'} (provisional new {new_eid})",
                    f"Provisional new entity proposed from episode {episode_id} "
                    f"({decision.request_format})",
                    now,
                ),
            )
            cur = conn.execute(
                """
                INSERT INTO entity_episode_links (
                    entity_id, episode_id, status, confidence, source, reason, created_utc
                ) VALUES (?, ?, 'proposed', ?, 'decision_model_new_entity', ?, ?)
                """,
                (
                    new_eid,
                    episode_id,
                    chosen_prob,
                    f"Proposed novel instance from {episode_id}: choice=none "
                    f"p={chosen_prob:.3f} margin={margin:.3f}",
                    now,
                ),
            )
            ep_link_id = int(cur.lastrowid)
            chosen_entity_id = new_eid
    else:
        policy_outcome = "uncertain_unlinked"

    judgment_id = record_judgment(
        conn,
        d,
        policy_outcome=policy_outcome,
        chosen_entity_id=chosen_entity_id,
        episode_link_id=ep_link_id,
        now=now,
    )

    return {
        "judgment_id": judgment_id,
        "query_episode_id": episode_id,
        "query_obs_id": d["q_obs"]["obs_id"],
        "candidate_episodes": d["cand_ep_map"],
        "model": decision.returned_model or decision.requested_model,
        "choice": choice,
        "choice_is_argmax": d["choice_is_argmax"],
        "calibrated": decision.calibrated,
        "chosen_entity_id": chosen_entity_id,
        "probabilities": d["probs"],
        "choice_confidence": decision.choice_confidence,
        "any_match_noul": decision.any_match_noul,
        "top_prob": round(d["top_prob"], 4),
        "margin": round(margin, 4),
        "policy_outcome": policy_outcome,
        "episode_link_id": ep_link_id,
        "latency_ms": decision.latency_ms,
        "cost_usd": decision.cost_usd,
    }
