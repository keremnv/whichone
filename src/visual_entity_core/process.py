"""Unattended System-One-only episode linking (`process-run`) and identity export.

Design (v0.2, no System Two):

* Episodes are processed causally in (run_id, start time) order. Each episode is compared
  only against entities that already have accepted links strictly before it.
* A decision model (System One) answers one open-set question per episode. A strict
  auto-accept gate turns confident answers into ``accepted`` links (source
  ``system_one_auto``); everything else is recorded as an abstention and left unlinked.
  Abstentions never enter the trusted gallery, so they cannot cause later false merges.
* Hard, domain-agnostic constraint: an entity that is visible in the same run at the same
  time as the query episode is never offered as a candidate (one object, one place).
* The first episode with no eligible candidates bootstraps a new entity without a model
  call (source ``bootstrap_no_candidates``); this is a fact about the gallery, not a guess.
* Every model call, its raw probabilities, and the gate outcome stay in
  ``identity_judgments`` so every link is auditable and revisable later.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from .episodes import build_trusted_episode_gallery
from .pipeline import decide_episode, passes_gate, record_judgment
from .protocols import CandidateRetriever, DecisionModelAdapter
from .store import episode_has_accepted_link, next_entity_id, utc_now

AUTO_OUTCOMES = ("auto_linked", "auto_new_entity")


@dataclass(frozen=True)
class AutoLinkPolicy:
    """Fail-closed auto-accept gate for unattended linking.

    Linking to an existing entity (risk: false merge) is gated more strictly than creating a
    new entity (risk: false split). Defaults come from the held-out re-ID experiment, where
    correct decisions averaged ~0.91-0.95 confidence and errors ~0.66-0.72.
    """

    link_min_prob: float = 0.85
    link_min_margin: float = 0.30
    new_min_prob: float = 0.60
    new_min_margin: float = 0.15
    require_calibrated: bool = True
    require_choice_argmax: bool = True


class RecencyRetriever:
    """Causal candidate retriever for unattended linking.

    1. Drops entities that have an accepted episode overlapping the query in the same run.
    2. Optionally keeps only entities whose observations share the query's class name
       (``strict_class=True`` returns no candidates rather than falling back to all).
    3. Orders by most recently seen first and caps at ``max_candidates``.
    """

    def __init__(self, *, strict_class: bool = True, exclude_concurrent: bool = True) -> None:
        self.strict_class = strict_class
        self.exclude_concurrent = exclude_concurrent

    def retrieve(
        self,
        conn: sqlite3.Connection,
        *,
        query_episode_id: str,
        gallery: list[dict[str, Any]],
        max_candidates: int | None = None,
        class_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        blocked = (
            concurrent_entity_ids(conn, query_episode_id) if self.exclude_concurrent else set()
        )
        filtered = [c for c in gallery if c["entity_id"] not in blocked]
        if class_filter:
            cf = class_filter.strip().lower()
            matched = [
                c
                for c in filtered
                if any(
                    str(o.get("class_name") or "").strip().lower() == cf
                    for o in c.get("all_past_obs") or []
                )
            ]
            if matched or self.strict_class:
                filtered = matched

        def last_seen(c: dict[str, Any]) -> tuple[int, float]:
            o = c["all_past_obs"][-1]
            return (int(o["run_id"]), float(o["timestamp_s"] or 0.0))

        filtered.sort(key=last_seen, reverse=True)
        if max_candidates is not None and max_candidates > 0:
            filtered = filtered[:max_candidates]
        return filtered


def concurrent_entity_ids(conn: sqlite3.Connection, episode_id: str) -> set[str]:
    """Entities with an accepted episode in the same run that overlaps this episode in time."""
    rows = conn.execute(
        """
        SELECT DISTINCT l.entity_id
        FROM appearance_episodes q
        JOIN appearance_episodes ep
          ON ep.run_id = q.run_id AND ep.episode_id != q.episode_id
        JOIN entity_episode_links l
          ON l.episode_id = ep.episode_id AND l.status = 'accepted'
        WHERE q.episode_id = ?
          AND ep.start_frame <= q.end_frame
          AND ep.end_frame >= q.start_frame
        """,
        (episode_id,),
    ).fetchall()
    return {str(r["entity_id"]) for r in rows}


def dominant_class(conn: sqlite3.Connection, episode_id: str) -> str | None:
    rows = conn.execute(
        """
        SELECT o.class_name FROM episode_observations eo
        JOIN observations o ON o.obs_id = eo.obs_id
        WHERE eo.episode_id = ? AND o.class_name IS NOT NULL
        """,
        (episode_id,),
    ).fetchall()
    counts = Counter(str(r["class_name"]).strip().lower() for r in rows)
    return counts.most_common(1)[0][0] if counts else None


def _check_schema_supports_auto(conn: sqlite3.Connection) -> None:
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='identity_judgments'"
    ).fetchone()
    if row is None or "auto_linked" not in str(row["sql"]):
        raise RuntimeError(
            "This database predates v0.2 unattended linking (identity_judgments lacks the "
            "'auto_linked' outcome). Re-ingest into a database initialised by v0.2."
        )


def _pending_episodes(
    conn: sqlite3.Connection, run_ids: list[int], min_obs: int, retry_abstained: bool
) -> list[sqlite3.Row]:
    placeholders = ",".join("?" for _ in run_ids)
    judged_clause = (
        ""
        if retry_abstained
        else "AND NOT EXISTS (SELECT 1 FROM judgment_episode_context jc "
        "WHERE jc.query_episode_id = ep.episode_id "
        "AND CASE WHEN json_valid(jc.prompt_context_json) "
        "THEN json_extract(jc.prompt_context_json, '$.identity_query.version') IS NULL "
        "ELSE 1 END)"
    )
    return conn.execute(
        f"""
        SELECT ep.* FROM appearance_episodes ep
        WHERE ep.run_id IN ({placeholders})
          AND ep.obs_count >= ?
          AND NOT EXISTS (
              SELECT 1 FROM entity_episode_links l
              WHERE l.episode_id = ep.episode_id AND l.status = 'accepted'
          )
          {judged_clause}
        ORDER BY ep.run_id, COALESCE(ep.start_timestamp_s, ep.start_frame, 0),
                 ep.track_pk, ep.episode_index
        """,
        (*run_ids, int(min_obs)),
    ).fetchall()


def _new_entity(
    conn: sqlite3.Connection, episode_id: str, label: str, source: str, conf: float | None
) -> tuple[str, int]:
    now = utc_now()
    eid = next_entity_id(conn, "ent")
    conn.execute(
        "INSERT INTO entities (entity_id, label, notes, created_utc) VALUES (?, ?, ?, ?)",
        (eid, label, f"Created by unattended linking from {episode_id} ({source})", now),
    )
    cur = conn.execute(
        """
        INSERT INTO entity_episode_links (
            entity_id, episode_id, status, confidence, source, reason, created_utc
        ) VALUES (?, ?, 'accepted', ?, ?, ?, ?)
        """,
        (eid, episode_id, conf, source, f"{source} for {episode_id}", now),
    )
    return eid, int(cur.lastrowid)


def process_runs(
    conn: sqlite3.Connection,
    *,
    run_ids: list[int],
    decision_adapter: DecisionModelAdapter,
    policy: AutoLinkPolicy | None = None,
    retriever: CandidateRetriever | None = None,
    max_candidates: int = 6,
    max_views: int = 2,
    min_obs: int = 3,
    use_class_filter: bool = True,
    with_context: bool = False,
    max_decisions: int | None = None,
    max_cost_usd: float | None = None,
    max_consecutive_errors: int = 5,
    retry_abstained: bool = False,
    progress: Any = None,
) -> dict[str, Any]:
    """Link every pending episode of ``run_ids`` without human or System Two review.

    Stops early (and says so in ``stopped_reason``) on the decision or cost budget, or after
    ``max_consecutive_errors`` adapter failures in a row. Safe to re-run: resolved episodes
    and (unless ``retry_abstained``) already-judged episodes are skipped.
    """
    _check_schema_supports_auto(conn)
    pol = policy or AutoLinkPolicy()
    ret = retriever or RecencyRetriever()
    pending = _pending_episodes(conn, run_ids, min_obs, retry_abstained)

    counts: Counter[str] = Counter()
    spent = 0.0
    decisions = 0
    consecutive_errors = 0
    stopped_reason: str | None = None
    errors: list[dict[str, str]] = []

    for idx, ep in enumerate(pending):
        episode_id = str(ep["episode_id"])
        if max_decisions is not None and decisions >= max_decisions:
            stopped_reason = f"max_decisions={max_decisions} reached"
            break
        if max_cost_usd is not None and spent >= max_cost_usd:
            stopped_reason = f"max_cost_usd={max_cost_usd} reached (spent {spent:.4f})"
            break

        cls = dominant_class(conn, episode_id)
        label = cls or "object"
        _, raw_gallery = build_trusted_episode_gallery(
            conn, query_episode_id=episode_id, max_views=max_views
        )
        eligible = ret.retrieve(
            conn,
            query_episode_id=episode_id,
            gallery=raw_gallery,
            max_candidates=max_candidates,
            class_filter=cls if use_class_filter else None,
        )
        if not eligible:
            with conn:
                if not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                if episode_has_accepted_link(conn, episode_id):
                    counts["already_resolved"] += 1
                else:
                    _new_entity(conn, episode_id, label, "bootstrap_no_candidates", None)
                    counts["bootstrap_new_entity"] += 1
            continue

        try:
            d = decide_episode(
                conn,
                episode_id=episode_id,
                decision_adapter=decision_adapter,
                retriever=_FixedRetriever(eligible),
                max_views=max_views,
                with_context=with_context,
            )
        except Exception as exc:  # adapter/network failure: leave unresolved, keep going
            consecutive_errors += 1
            counts["decision_error"] += 1
            errors.append({"episode_id": episode_id, "error": f"{type(exc).__name__}: {exc}"})
            if consecutive_errors >= max_consecutive_errors:
                stopped_reason = f"{consecutive_errors} consecutive decision errors"
                break
            continue
        consecutive_errors = 0
        decisions += 1
        spent += float(d["decision"].cost_usd or 0.0)

        gate = dict(
            require_calibrated=pol.require_calibrated,
            require_choice_argmax=pol.require_choice_argmax,
        )
        choice = d["choice"]
        model_name = d["decision"].returned_model or d["decision"].requested_model
        now = utc_now()
        link_id: int | None = None
        entity_id: str | None = None
        if choice in d["slot_map"] and passes_gate(
            d, min_prob=pol.link_min_prob, min_margin=pol.link_min_margin, **gate
        ):
            outcome = "auto_linked"
            entity_id = d["slot_map"][choice]["entity_id"]
        elif choice == "none" and passes_gate(
            d, min_prob=pol.new_min_prob, min_margin=pol.new_min_margin, **gate
        ):
            outcome = "auto_new_entity"
        else:
            outcome = "uncertain_unlinked"

        with conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            # Another caller may have applied an identity while the model was running.
            if episode_has_accepted_link(conn, episode_id):
                outcome = "already_resolved"
                entity_id = None
            elif outcome == "auto_linked":
                cur = conn.execute(
                    """
                    INSERT INTO entity_episode_links (
                        entity_id, episode_id, status, confidence, source, reason, created_utc
                    ) VALUES (?, ?, 'accepted', ?, 'system_one_auto', ?, ?)
                    """,
                    (
                        entity_id,
                        episode_id,
                        d["chosen_prob"],
                        f"Auto-linked by {model_name}: "
                        f"p={d['chosen_prob']:.3f} margin={d['margin']:.3f}",
                        now,
                    ),
                )
                link_id = int(cur.lastrowid)
            elif outcome == "auto_new_entity":
                entity_id, link_id = _new_entity(
                    conn, episode_id, label, "system_one_auto_new", d["chosen_prob"]
                )
            record_judgment(
                conn,
                d,
                policy_outcome="uncertain_unlinked" if outcome == "already_resolved" else outcome,
                chosen_entity_id=entity_id,
                episode_link_id=link_id,
                now=now,
            )
        counts[outcome] += 1
        if progress is not None:
            progress(idx + 1, len(pending), episode_id, outcome, spent)

    return {
        "run_ids": run_ids,
        "policy": asdict(pol),
        "episodes_pending": len(pending),
        "decisions": decisions,
        "cost_usd": round(spent, 6),
        "outcomes": dict(counts),
        "stopped_reason": stopped_reason,
        "errors": errors[:20],
    }


class _FixedRetriever:
    """Hands decide_episode an already-filtered candidate list."""

    def __init__(self, gallery: list[dict[str, Any]]) -> None:
        self._gallery = gallery

    def retrieve(self, conn: sqlite3.Connection, **_: Any) -> list[dict[str, Any]]:
        return self._gallery


def export_identities(conn: sqlite3.Connection, run_ids: list[int]) -> list[dict[str, Any]]:
    """One row per observation with its resolved identity.

    ``identity_source`` is ``entity`` (accepted link on this episode), ``native_track``
    (episode unresolved but another episode of the same native track is linked: inherit the
    detector/tracker's own continuity), or ``unresolved`` (own track-level id). Unresolved
    episodes therefore fall back to the base tracker's identity, never to a guess.
    """
    placeholders = ",".join("?" for _ in run_ids)
    rows = conn.execute(
        f"""
        SELECT o.obs_id, o.run_id, r.media_name, o.frame_index, o.timestamp_s, o.class_name,
               o.confidence, o.bbox_x1, o.bbox_y1, o.bbox_x2, o.bbox_y2,
               t.track_pk, t.native_track_id, ep.episode_id, ep.start_frame,
               (SELECT l.entity_id FROM entity_episode_links l
                 WHERE l.episode_id = ep.episode_id AND l.status = 'accepted'
                 ORDER BY l.episode_link_id DESC LIMIT 1) AS entity_id
        FROM observations o
        JOIN runs r ON r.run_id = o.run_id
        JOIN native_tracks t ON t.track_pk = o.track_pk
        LEFT JOIN episode_observations eo ON eo.obs_id = o.obs_id
        LEFT JOIN appearance_episodes ep ON ep.episode_id = eo.episode_id
        WHERE o.run_id IN ({placeholders})
        ORDER BY o.run_id, COALESCE(o.frame_index, -1), o.obs_id
        """,
        tuple(run_ids),
    ).fetchall()

    # Per native track: linked episodes ordered by start frame, for nearest-episode inheritance.
    linked_by_track: dict[int, list[tuple[int, str]]] = {}
    for r in rows:
        if r["entity_id"] is not None and r["start_frame"] is not None:
            linked_by_track.setdefault(int(r["track_pk"]), [])
            pair = (int(r["start_frame"]), str(r["entity_id"]))
            if pair not in linked_by_track[int(r["track_pk"])]:
                linked_by_track[int(r["track_pk"])].append(pair)

    out: list[dict[str, Any]] = []
    for r in rows:
        tpk = int(r["track_pk"])
        if r["entity_id"] is not None:
            ident, src = str(r["entity_id"]), "entity"
        elif linked_by_track.get(tpk):
            f = int(r["frame_index"] or 0)
            ident = min(linked_by_track[tpk], key=lambda p: abs(p[0] - f))[1]
            src = "native_track"
        else:
            ident, src = f"unres_r{r['run_id']}_t{tpk}", "unresolved"
        out.append(
            {
                "obs_id": int(r["obs_id"]),
                "run_id": int(r["run_id"]),
                "media_name": str(r["media_name"]),
                "frame_index": r["frame_index"],
                "timestamp_s": r["timestamp_s"],
                "class_name": r["class_name"],
                "confidence": r["confidence"],
                "bbox_xyxy": [r["bbox_x1"], r["bbox_y1"], r["bbox_x2"], r["bbox_y2"]],
                "native_track_id": str(r["native_track_id"]),
                "episode_id": r["episode_id"],
                "identity": ident,
                "identity_source": src,
            }
        )
    return out
