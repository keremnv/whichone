"""Verify the identity-query contract and its audit and application semantics."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from visual_entity_core import (
    CandidateEvidence,
    ContextEvidence,
    DecisionResult,
    IdentityQuery,
    QueryVariant,
    apply_identity_query,
    derive_episodes_for_run,
    execute_readonly_sql,
    import_records,
    init_db,
    open_db,
    process_runs,
    review_episode_link,
    run_identity_query,
    run_identity_query_variants,
    seed_entity_from_episode,
)
from visual_entity_core.adapters import litellm_decision, yoloe_adapter
from visual_entity_core.cli import main


class RecordingDecision:
    def __init__(self, *, choice: str = "entity_1", calibrated: bool = True) -> None:
        self.choice = choice
        self.calibrated = calibrated
        self.calls: list[dict[str, Any]] = []

    def decide(self, **kwargs: Any) -> DecisionResult:
        self.calls.append(kwargs)
        alternatives = kwargs["questions"]["matched_entity"]["criteria"]
        share = 0.05 / (len(alternatives) - 1)
        return DecisionResult(
            choice=self.choice,
            probabilities={slot: 0.95 if slot == self.choice else share for slot in alternatives},
            calibrated=self.calibrated,
            requested_model="local-fixture",
        )


@pytest.fixture
def video_tracks(tmp_path: Path):
    frame = tmp_path / "frame.png"
    Image.new("RGB", (240, 160), (170, 120, 90)).save(frame)
    observations = [
        {
            "object_id": track,
            "frame_index": frame_idx,
            "bbox_xyxy": [x, 20, x + 60, 100],
            "class_name": "case",
            "keyframe_path": str(frame),
        }
        for track, frames, x in (
            ("A", (1, 2), 30),
            ("B", (1, 2), 140),
            ("return", (20, 21), 30),
            ("overlap", (20, 21), 140),
            ("future", (30, 31), 30),
        )
        for frame_idx in frames
    ]
    db = tmp_path / "identity.sqlite3"
    with closing(init_db(db)) as conn:
        run = import_records(
            conn,
            {
                "model": "fixture",
                "media": frame.name,
                "media_kind": "image",
                "media_size_wh": [240, 160],
                "fps": 2.0,
                "observations": observations,
            },
            source_json_path=tmp_path / "records.json",
            media_path=frame,
        )
        run_id = run["run_id"]
        episodes = {
            row["native_track_id"]: row["episode_id"]
            for row in derive_episodes_for_run(conn, run_id=run_id)["episodes"]
        }
        obs_ids: dict[str, list[int]] = {}
        for row in conn.execute(
            """
            SELECT t.native_track_id, o.obs_id
            FROM observations o JOIN native_tracks t USING (track_pk)
            ORDER BY o.frame_index, o.obs_id
            """
        ):
            obs_ids.setdefault(row["native_track_id"], []).append(row["obs_id"])
        for entity in ("A", "B"):
            seed_entity_from_episode(conn, episode_id=episodes[entity], entity_id=entity)
    return db, episodes, obs_ids, run_id


def test_paired_query_preserves_pixels_and_records_context_and_application(video_tracks) -> None:
    db, episodes, obs, _ = video_tracks
    model = RecordingDecision()
    request = IdentityQuery(
        episode_id=episodes["return"],
        query_obs_id=obs["return"][0],
        candidates=(CandidateEvidence("B", (obs["B"][1],)), CandidateEvidence("A", (obs["A"][0],))),
    )
    with closing(open_db(db)) as conn:
        baseline = run_identity_query(conn, request, decision_adapter=model)
        model.choice = "entity_2"
        contextual = run_identity_query(
            conn,
            replace(
                request,
                context_fields=("time", "position"),
                evidence=(
                    ContextEvidence(
                        obs_ids=(obs["A"][1],),
                        entity_id="A",
                        note="A white tape stripe is visible.",
                        facts={"appearance_similarity": 0.78},
                    ),
                ),
            ),
            decision_adapter=model,
        )
        assert baseline["entity_id"] == "B"
        assert contextual["entity_id"] == "A"
        assert contextual["candidates"]["entity_2"]["observation_episode_ids"] == [episodes["A"]]
        assert contextual["context"]["query"]["obs_id"] == obs["return"][0]
        assert contextual["context"]["candidates"]["entity_2"]["elapsed_s"] == 9.0
        assert contextual["context"]["caller_evidence"][0]["obs_ids"] == [obs["A"][1]]
        image_only, with_context = model.calls
        for key in ("query_image", "candidates", "questions"):
            assert image_only[key] == with_context[key]
        assert image_only["query_context"] is None

        audit_row = conn.execute(
            "SELECT prompt_context_json, episode_link_id FROM judgment_episode_context "
            "WHERE judgment_id = ?",
            (contextual["judgment_id"],),
        ).fetchone()
        audit = json.loads(audit_row["prompt_context_json"])["identity_query"]
        assert audit["model_context"] == with_context["query_context"]
        assert audit["outcome"] == "match"
        assert audit_row["episode_link_id"] is None

        applied = apply_identity_query(conn, contextual["judgment_id"])
        assert applied["status"] == "accepted"
        again = apply_identity_query(conn, contextual["judgment_id"])
        assert again["episode_link_id"] == applied["episode_link_id"]
        assert again["already_applied"] is True
        with pytest.raises(ValueError, match="already has an accepted identity"):
            apply_identity_query(conn, baseline["judgment_id"])

    result = execute_readonly_sql(
        db,
        "SELECT linked_entity_id, current_link_status FROM v_episode_judgments_audit "
        f"WHERE judgment_id = {contextual['judgment_id']}",
    )
    assert result["rows"] == [{"linked_entity_id": "A", "current_link_status": "accepted"}]


def test_no_match_abstain_and_no_candidates_stay_unlinked(video_tracks) -> None:
    db, episodes, _, _ = video_tracks
    request = IdentityQuery(episode_id=episodes["return"], candidates=(CandidateEvidence("A"),))
    no_match = RecordingDecision(choice="none")
    uncalibrated = RecordingDecision(calibrated=False)
    with closing(open_db(db)) as conn:
        no_candidates = run_identity_query(
            conn, IdentityQuery(episodes["A"]), decision_adapter=no_match
        )
        assert no_candidates["outcome"] == "no_candidates"
        assert no_candidates["judgment_id"] is None
        assert not no_match.calls
        for expected, model in (("no_match", no_match), ("abstained", uncalibrated)):
            result = run_identity_query(conn, request, decision_adapter=model)
            assert result["outcome"] == expected
            with pytest.raises(ValueError, match="not an applicable"):
                apply_identity_query(conn, result["judgment_id"])
        assert conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM entity_episode_links").fetchone()[0] == 2


def test_rejects_wrong_scope_and_stale_evidence(video_tracks) -> None:
    db, episodes, obs, _ = video_tracks
    model = RecordingDecision()
    request = IdentityQuery(
        episode_id=episodes["return"], candidates=(CandidateEvidence("A", (obs["A"][0],)),)
    )
    with closing(open_db(db)) as conn:
        seed_entity_from_episode(conn, episode_id=episodes["future"], entity_id="A")
        for bad_request in (
            replace(request, query_obs_id=obs["B"][0]),
            replace(request, candidates=(CandidateEvidence("A", (obs["future"][0],)),)),
            replace(
                request,
                evidence=(ContextEvidence(obs_ids=(obs["B"][0],), entity_id="A", note="wrong"),),
            ),
        ):
            with pytest.raises(ValueError, match="outside the evidence scope"):
                run_identity_query(conn, bad_request, decision_adapter=model)
        assert not model.calls

        result = run_identity_query(conn, request, decision_adapter=model)
        seed_entity_from_episode(conn, episode_id=episodes["overlap"], entity_id="A")
        with pytest.raises(ValueError, match="no eligible trusted history"):
            apply_identity_query(conn, result["judgment_id"])

        alternative = replace(request, candidates=(CandidateEvidence("B"),))
        other = run_identity_query(conn, alternative, decision_adapter=model)
        original = conn.execute(
            "SELECT episode_link_id FROM entity_episode_links WHERE entity_id = 'B'"
        ).fetchone()[0]
        review_episode_link(conn, episode_link_id=original, decision="reject", reviewer="fixture")
        with pytest.raises(ValueError, match="no eligible trusted history"):
            apply_identity_query(conn, other["judgment_id"])


def test_query_does_not_remove_episode_from_pending_batch(video_tracks) -> None:
    db, episodes, _, run_id = video_tracks
    with closing(open_db(db)) as conn:
        stub = RecordingDecision()
        run_identity_query(conn, IdentityQuery(episodes["return"]), decision_adapter=stub)
        batch = process_runs(
            conn, run_ids=[run_id], decision_adapter=stub, min_obs=1, max_decisions=1
        )
        assert batch["outcomes"] == {"auto_linked": 1}
        row = conn.execute(
            "SELECT episode_id FROM entity_episode_links WHERE source = 'system_one_auto'"
        ).fetchone()
        assert row["episode_id"] == episodes["return"]


def test_application_retries_across_connections(video_tracks) -> None:
    db, episodes, _, _ = video_tracks
    with closing(open_db(db)) as conn:
        result = run_identity_query(
            conn, IdentityQuery(episodes["return"]), decision_adapter=RecordingDecision()
        )

    def apply(_: int) -> dict:
        with closing(open_db(db)) as conn:
            return apply_identity_query(conn, result["judgment_id"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        applications = list(pool.map(apply, range(2)))
    assert applications[0]["episode_link_id"] == applications[1]["episode_link_id"]
    assert sorted(item["already_applied"] for item in applications) == [False, True]


def test_batch_preserves_query_applied_while_it_waits_for_its_model(video_tracks) -> None:
    db, episodes, _, run_id = video_tracks
    with closing(open_db(db)) as conn:
        request = IdentityQuery(episodes["return"], candidates=(CandidateEvidence("A"),))
        match = run_identity_query(conn, request, decision_adapter=RecordingDecision())

        class CompetingDecision(RecordingDecision):
            def decide(self, **kwargs: Any) -> DecisionResult:
                with closing(open_db(db)) as other:
                    apply_identity_query(other, match["judgment_id"])
                return super().decide(**kwargs)

        batch = process_runs(
            conn,
            run_ids=[run_id],
            decision_adapter=CompetingDecision(choice="entity_2"),
            min_obs=1,
            max_decisions=1,
        )
        assert batch["outcomes"] == {"already_resolved": 1}
        links = conn.execute(
            "SELECT entity_id, source FROM entity_episode_links "
            "WHERE episode_id = ? AND status = 'accepted'",
            (episodes["return"],),
        ).fetchall()
        assert [tuple(row) for row in links] == [("A", "identity_query")]


def test_cli_ingest_video_and_query_use_configured_adapters(
    tmp_path: Path, video_tracks, monkeypatch, capsys
) -> None:
    db, episodes, obs_ids, _ = video_tracks
    media = tmp_path / "separate.mp4"
    media.touch()
    weights = tmp_path / "test.pt"
    weights.touch()
    records_path = tmp_path / "test-detections.json"

    class LocalTracker:
        def __init__(self, *, weights_path: Path) -> None:
            assert weights_path == weights

        def run(self, media_path: Path, *, out_records_json: Path, **kwargs: Any) -> dict:
            assert media_path == media
            assert kwargs["prompt"] == "case"
            records = {
                "media": media.name,
                "media_kind": "video",
                "fps": 2,
                "media_size_wh": [120, 64],
                "observations": [{"object_id": "0", "frame_index": 0, "bbox_xyxy": [2, 2, 20, 20]}],
            }
            out_records_json.write_text(json.dumps(records), encoding="utf-8")
            return records

    monkeypatch.setattr(yoloe_adapter, "YOLOEAdapter", LocalTracker)
    assert (
        main(
            [
                "--db",
                str(db),
                "ingest-video",
                "--media",
                str(media),
                "--weights",
                str(weights),
                "--out-records",
                str(records_path),
                "--prompt",
                "case",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["episodes"]["episodes_created"] == 1

    model = RecordingDecision()
    monkeypatch.setattr(litellm_decision, "LiteLLMDecisionAdapter", lambda **_: model)
    request = tmp_path / "query.json"
    request.write_text(
        json.dumps(
            {
                "episode_id": episodes["return"],
                "candidates": [{"entity_id": "A", "obs_ids": [obs_ids["A"][0]]}],
                "context_fields": ["time"],
            }
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "--db",
                str(db),
                "query-identity",
                "--request",
                str(request),
                "--model",
                "fixture",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["entity_id"] == "A"
    assert "elapsed_s" in model.calls[0]["query_context"]


def test_variants_pin_identical_images_and_change_only_caller_evidence(video_tracks) -> None:
    db, episodes, obs, _ = video_tracks
    model = RecordingDecision()
    request = IdentityQuery(episode_id=episodes["return"])
    grounded = ContextEvidence(obs_ids=(obs["A"][1],), entity_id="A", note="Tape on A.")
    misleading = ContextEvidence(obs_ids=(obs["B"][1],), entity_id="B", note="Tape on B.")
    with closing(open_db(db)) as conn:
        out = run_identity_query_variants(
            conn,
            request,
            [
                QueryVariant("images_only"),
                QueryVariant("grounded", (grounded,)),
                QueryVariant("misleading", (misleading,)),
            ],
            decision_adapter=model,
            group_id="pair-1",
        )
    assert [v["variant"]["label"] for v in out["variants"]] == [
        "images_only",
        "grounded",
        "misleading",
    ]
    assert out["query_obs_id"] is not None and len(out["candidates"]) == 2
    # Every arm sent byte-identical images in the same order; only the text differed.
    first = model.calls[0]
    for call in model.calls[1:]:
        assert call["query_image"]["sha256"] == first["query_image"]["sha256"]
        assert [lb for lb, _ in call["candidates"]] == [lb for lb, _ in first["candidates"]]
        assert [[v["sha256"] for v in views] for _, views in call["candidates"]] == [
            [v["sha256"] for v in views] for _, views in first["candidates"]
        ]
    assert first["query_context"] is None
    assert "Tape on A." in model.calls[1]["query_context"]
    assert "Tape on B." in model.calls[2]["query_context"]

    rows = execute_readonly_sql(
        db,
        "SELECT variant_group, variant_label, input_image_sha256, query_outcome "
        "FROM v_identity_query_variants ORDER BY judgment_id",
    )["rows"]
    assert [r["variant_label"] for r in rows] == ["images_only", "grounded", "misleading"]
    assert {r["variant_group"] for r in rows} == {"pair-1"}
    assert len({r["input_image_sha256"] for r in rows}) == 1


def test_variants_reject_bad_arms_before_any_model_call(video_tracks) -> None:
    db, episodes, obs, _ = video_tracks
    model = RecordingDecision()
    request = IdentityQuery(episode_id=episodes["return"])
    out_of_scope = ContextEvidence(obs_ids=(obs["future"][0],), entity_id="A", note="Leak.")
    with closing(open_db(db)) as conn:
        with pytest.raises(ValueError, match="unique, non-empty label"):
            run_identity_query_variants(
                conn, request, [QueryVariant("a"), QueryVariant("a")], decision_adapter=model
            )
        with pytest.raises(ValueError, match="outside the evidence scope"):
            run_identity_query_variants(
                conn,
                request,
                [QueryVariant("ok"), QueryVariant("leak", (out_of_scope,))],
                decision_adapter=model,
            )
        assert conn.execute("SELECT COUNT(*) FROM identity_judgments").fetchone()[0] == 0
    assert model.calls == []


def test_cli_query_identity_variants(tmp_path: Path, video_tracks, monkeypatch, capsys) -> None:
    db, episodes, obs, _ = video_tracks
    model = RecordingDecision()
    monkeypatch.setattr(litellm_decision, "LiteLLMDecisionAdapter", lambda **_: model)
    request = tmp_path / "query.json"
    request.write_text(json.dumps({"episode_id": episodes["return"]}), encoding="utf-8")
    variants = tmp_path / "variants.json"
    variants.write_text(
        json.dumps(
            [
                {"label": "images_only"},
                {
                    "label": "grounded",
                    "evidence": [{"obs_ids": [obs["A"][1]], "entity_id": "A", "note": "Tape."}],
                },
            ]
        ),
        encoding="utf-8",
    )
    args = ["--db", str(db), "query-identity-variants", "--request", str(request)]
    args += ["--variants", str(variants), "--model", "fixture", "--group-id", "g"]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["group_id"] == "g"
    assert [v["variant"]["label"] for v in result["variants"]] == ["images_only", "grounded"]
