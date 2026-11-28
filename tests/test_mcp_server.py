"""End-to-end MCP server tests: read-only defaults, ImageContent payloads, opt-in review."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image

from visual_entity_core import (
    DecisionResult,
    derive_episodes_for_run,
    import_records,
    init_db,
    seed_entity_from_episode,
)
from visual_entity_core.mcp_server import create_mcp_server


def _unwrap_content(res: Any) -> list[Any]:
    if hasattr(res, "content"):
        return list(res.content)
    if isinstance(res, tuple):
        return list(res[0])
    return list(res)


def _fixture_db(tmp_path: Path) -> tuple[Path, str, str, int]:
    p0 = tmp_path / "f0.png"
    p1 = tmp_path / "f1.png"
    Image.new("RGB", (240, 180), (190, 60, 60)).save(p0)
    Image.new("RGB", (240, 180), (60, 80, 190)).save(p1)
    recs = {
        "model": "mcp-fixture",
        "media": "f0.png",
        "media_kind": "image",
        "media_size_wh": [240, 180],
        "fps": 2.0,
        "prompt": "mug",
        "observations": [
            {
                "object_id": "0",
                "frame_index": 0,
                "class_name": "mug",
                "bbox_xyxy": [30, 30, 110, 110],
                "confidence": 0.9,
                "keyframe_path": str(p0),
            },
            {
                "object_id": "0",
                "frame_index": 10,
                "class_name": "mug",
                "bbox_xyxy": [100, 50, 190, 140],
                "confidence": 0.87,
                "keyframe_path": str(p1),
            },
        ],
    }
    db = tmp_path / "mcp.sqlite3"
    conn = init_db(db, reset=True)
    try:
        imp = import_records(conn, recs, source_json_path=tmp_path / "recs.json")
        der = derive_episodes_for_run(conn, run_id=imp["run_id"], gap_seconds=1.5)
        ep0, ep1 = der["episodes"][0]["episode_id"], der["episodes"][1]["episode_id"]
        seed_entity_from_episode(conn, episode_id=ep0, entity_id="ent_001")
        prop = seed_entity_from_episode(
            conn, episode_id=ep1, entity_id="ent_002", status="proposed"
        )
        return db, ep0, ep1, int(prop["episode_link_id"])
    finally:
        conn.close()


def test_mcp_server_readonly_default_and_native_image_content(tmp_path: Path) -> None:
    db, ep0, ep1, _prop_id = _fixture_db(tmp_path)
    mcp = create_mcp_server(db, allow_review=False)

    async def _run() -> None:
        tools = await mcp.list_tools()
        names = {t.name for t in tools}
        assert names == {
            "get_agent_instructions",
            "get_schema",
            "run_sql_query",
            "inspect_observation",
            "compare_observations",
        }
        assert "review_link" not in names

        sch_items = _unwrap_content(await mcp.call_tool("get_schema", {}))
        sch_json = json.loads(sch_items[0].text)
        assert "native_tracks" in sch_json["tables"]

        bad_items = _unwrap_content(
            await mcp.call_tool("run_sql_query", {"sql": "DELETE FROM observations"})
        )
        assert "error" in json.loads(bad_items[0].text)

        good_items = _unwrap_content(
            await mcp.call_tool(
                "run_sql_query", {"sql": "SELECT COUNT(*) AS n FROM appearance_episodes"}
            )
        )
        assert json.loads(good_items[0].text)["rows"][0]["n"] == 2

        insp_items = _unwrap_content(
            await mcp.call_tool(
                "inspect_observation", {"obs_id": 1, "view": "frame", "image_format": "JPEG"}
            )
        )
        assert len(insp_items) == 2
        meta = json.loads(insp_items[0].text)
        assert meta["accepted_entity_ids"] == ["ent_001"]
        assert insp_items[1].type == "image"
        mime = getattr(insp_items[1], "mime_type", getattr(insp_items[1], "mimeType", None))
        assert mime == "image/jpeg"
        img_bytes = base64.b64decode(insp_items[1].data)
        with Image.open(io.BytesIO(img_bytes)) as im:
            assert im.size == (240, 180)

        cmp_items = _unwrap_content(
            await mcp.call_tool(
                "compare_observations", {"episode_ids": [ep0, ep1], "tile_size": 160}
            )
        )
        assert len(cmp_items) == 2
        cmp_meta = json.loads(cmp_items[0].text)
        assert cmp_meta["panel_count"] == 2
        assert cmp_items[1].type == "image"

    asyncio.run(_run())


def test_mcp_server_opt_in_review_tool(tmp_path: Path) -> None:
    db, _ep0, _ep1, prop_id = _fixture_db(tmp_path)
    mcp = create_mcp_server(db, allow_review=True)

    async def _run() -> None:
        tools = await mcp.list_tools()
        assert "review_link" in {t.name for t in tools}
        items = _unwrap_content(
            await mcp.call_tool(
                "review_link",
                {"episode_link_id": prop_id, "decision": "accept", "reason": "verified"},
            )
        )
        data = json.loads(items[0].text)
        assert data["new_status"] == "accepted"

    asyncio.run(_run())


def test_mcp_identity_query_and_apply(tmp_path: Path) -> None:
    db, _, query_episode, _ = _fixture_db(tmp_path)

    class LocalDecision:
        calibrated = False

        def decide(self, **kwargs: Any) -> DecisionResult:
            assert "elapsed_s" in kwargs["query_context"]
            return DecisionResult(
                choice="entity_1",
                probabilities={"entity_1": 0.96, "none": 0.04},
                calibrated=self.calibrated,
                requested_model="local-mcp-test",
            )

    adapter = LocalDecision()
    query_only = create_mcp_server(db, decision_adapter=adapter)
    with_apply = create_mcp_server(db, decision_adapter=adapter, allow_identity_apply=True)

    async def _run() -> None:
        assert "apply_identity_match" not in {tool.name for tool in await query_only.list_tools()}
        params = {
            "request": {
                "episode_id": query_episode,
                "candidates": [{"entity_id": "ent_001", "obs_ids": [1]}],
                "context_fields": ["time"],
                "policy": {"min_prob": 0.90},
            }
        }
        first = _unwrap_content(await query_only.call_tool("query_identity", params))
        assert json.loads(first[0].text)["outcome"] == "abstained"

        adapter.calibrated = True
        second = _unwrap_content(await with_apply.call_tool("query_identity", params))
        judgment_id = json.loads(second[0].text)["judgment_id"]
        applied = _unwrap_content(
            await with_apply.call_tool("apply_identity_match", {"judgment_id": judgment_id})
        )
        assert json.loads(applied[0].text)["entity_id"] == "ent_001"

        sql = (
            f"SELECT entity_id FROM v_entity_trusted_timeline WHERE episode_id = '{query_episode}'"
        )
        result = _unwrap_content(await with_apply.call_tool("run_sql_query", {"sql": sql}))
        assert json.loads(result[0].text)["rows"] == [{"entity_id": "ent_001"}]

    asyncio.run(_run())
