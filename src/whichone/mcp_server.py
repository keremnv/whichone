"""Thin MCP server wrapper over Core read-only primitives (`[mcp]` optional extra).

Security defaults:
  - Read-only by default: exposes ONLY `get_agent_instructions`, `get_schema`,
    `run_sql_query`, `inspect_observation`, and `compare_observations`.
  - Every query passes through `sql_query.open_strict_readonly` (`?mode=ro`,
    `PRAGMA query_only=ON`, SQLite authorizer whitelist, row/timeout caps).
  - Visual tools enforce hard tile/panel/format caps and return native MCP ImageContent
    alongside compact provenance JSON.
  - Identity queries require a configured decision adapter. Applying them and
    reviewing links require separate opt-ins.
"""

from __future__ import annotations

import base64
import json
from contextlib import closing
from pathlib import Path
from typing import Any

from .agent_docs import AGENT_INSTRUCTIONS, SCHEMA_SUMMARY
from .identity_query import IdentityQuery, apply_identity_query, run_identity_query
from .inspect_obs import (
    InspectError,
    compare_observations_bytes,
    inspect_observation_bytes,
)
from .protocols import DecisionModelAdapter
from .sql_query import ReadOnlyQueryError, execute_readonly_sql, inspect_schema
from .store import open_db, review_episode_link

MCP_MAX_ROWS = 200
MCP_MAX_TILE_SIZE = 384
MCP_MAX_PANELS = 6


def create_mcp_server(
    db_path: Path,
    *,
    allow_review: bool = False,
    decision_adapter: DecisionModelAdapter | None = None,
    allow_identity_apply: bool = False,
    server_name: str = "visual-entity-memory",
) -> Any:
    """Create a configured MCPServer (mcp 2.x) or FastMCP (mcp 1.x) bound to db_path."""
    instructions = AGENT_INSTRUCTIONS
    if decision_adapter is not None:
        instructions += (
            "\nUse query_identity to judge one episode against historical candidates. "
            "Use observation IDs from SQL or visual inspection to reference evidence. "
            "A match is a recorded judgment; no_match is scoped to the candidates shown. "
            "The recorded request is in judgment_episode_context.prompt_context_json.\n"
        )
    if allow_identity_apply:
        instructions += (
            "\nUse apply_identity_match with a matching query's judgment ID to apply the link. "
            "Inspect the accepted identity in v_entity_trusted_timeline.\n"
        )

    try:
        from mcp.server.mcpserver import MCPServer as _ServerCls
    except ImportError:
        from mcp.server.fastmcp import FastMCP as _ServerCls

    from mcp.types import ImageContent, TextContent

    mcp = _ServerCls(server_name, instructions=instructions)
    resolved_db = db_path.resolve()

    @mcp.tool()
    def get_agent_instructions() -> str:
        """Return epistemic operating rules and schema summary for investigating this visual DB."""
        return f"{instructions}\n\n{SCHEMA_SUMMARY}"

    @mcp.tool()
    def get_schema() -> str:
        """Inspect all SQLite tables, columns, views, and applied extensions (read-only)."""
        return json.dumps(inspect_schema(resolved_db), indent=2)

    @mcp.tool()
    def run_sql_query(sql: str, max_rows: int = 100, timeout_s: float = 5.0) -> str:
        """Execute a single strictly read-only SELECT query against the visual-entity SQLite DB."""
        bounded_rows = max(1, min(MCP_MAX_ROWS, int(max_rows)))
        bounded_timeout = max(0.2, min(10.0, float(timeout_s)))
        try:
            res = execute_readonly_sql(
                resolved_db, sql, max_rows=bounded_rows, timeout_s=bounded_timeout
            )
            return json.dumps(res, indent=2)
        except ReadOnlyQueryError as exc:
            return json.dumps({"error": str(exc)})

    @mcp.tool()
    def inspect_observation(
        obs_id: int | None = None,
        episode_id: str | None = None,
        view: str = "crop",
        max_frames: int = 3,
        tile_size: int = 288,
        image_format: str = "JPEG",
    ) -> list[Any]:
        """Extract targeted raw pixels (`crop`, annotated `frame`, or episode `strip`)."""
        bounded_tile = max(96, min(MCP_MAX_TILE_SIZE, int(tile_size)))
        bounded_frames = max(1, min(MCP_MAX_PANELS, int(max_frames)))
        fmt = "PNG" if image_format.upper() == "PNG" else "JPEG"
        try:
            raw, mime, meta = inspect_observation_bytes(
                resolved_db,
                obs_id=obs_id,
                episode_id=episode_id,
                view=view,
                max_frames=bounded_frames,
                tile_size=bounded_tile,
                image_format=fmt,
            )
            return [
                TextContent(type="text", text=json.dumps(meta, indent=2)),
                ImageContent(
                    type="image",
                    data=base64.b64encode(raw).decode("ascii"),
                    mimeType=mime,
                ),
            ]
        except (InspectError, ReadOnlyQueryError) as exc:
            return [TextContent(type="text", text=json.dumps({"error": str(exc)}))]

    @mcp.tool()
    def compare_observations(
        obs_ids: list[int] | None = None,
        episode_ids: list[str] | None = None,
        tile_size: int = 256,
        cols: int = 3,
        image_format: str = "JPEG",
    ) -> list[Any]:
        """Render a labelled side-by-side comparison sheet across 2..6 observations/episodes."""
        bounded_tile = max(96, min(MCP_MAX_TILE_SIZE, int(tile_size)))
        total_req = len(obs_ids or []) + len(episode_ids or [])
        if total_req > MCP_MAX_PANELS:
            err = f"At most {MCP_MAX_PANELS} panels permitted via MCP (got {total_req})."
            return [TextContent(type="text", text=json.dumps({"error": err}))]
        fmt = "PNG" if image_format.upper() == "PNG" else "JPEG"
        try:
            raw, mime, meta = compare_observations_bytes(
                resolved_db,
                obs_ids=obs_ids,
                episode_ids=episode_ids,
                tile_size=bounded_tile,
                cols=cols,
                image_format=fmt,
            )
            return [
                TextContent(type="text", text=json.dumps(meta, indent=2)),
                ImageContent(
                    type="image",
                    data=base64.b64encode(raw).decode("ascii"),
                    mimeType=mime,
                ),
            ]
        except (InspectError, ReadOnlyQueryError) as exc:
            return [TextContent(type="text", text=json.dumps({"error": str(exc)}))]

    if decision_adapter is not None:

        @mcp.tool()
        def query_identity(request: IdentityQuery) -> str:
            """Judge one episode using selected historical evidence and record the result."""
            if not resolved_db.is_file():
                raise ValueError("Initialize the visual-entity database first.")
            with closing(open_db(resolved_db)) as conn:
                result = run_identity_query(conn, request, decision_adapter=decision_adapter)
            return json.dumps(result, indent=2)

    if allow_identity_apply:

        @mcp.tool()
        def apply_identity_match(judgment_id: int) -> str:
            """Apply a recorded identity-query match to the trusted entity timeline."""
            if not resolved_db.is_file():
                raise ValueError("Initialize the visual-entity database first.")
            with closing(open_db(resolved_db)) as conn:
                result = apply_identity_query(conn, judgment_id)
            return json.dumps(result, indent=2)

    if allow_review:

        @mcp.tool()
        def review_link(
            episode_link_id: int,
            decision: str,
            reviewer: str = "mcp_reviewer",
            reason: str | None = None,
        ) -> str:
            """Explicitly accept or reject a proposed episode-to-entity link (opt-in write tool)."""
            conn = open_db(resolved_db)
            try:
                res = review_episode_link(
                    conn,
                    episode_link_id=episode_link_id,
                    decision=decision,
                    reviewer=reviewer,
                    reason=reason,
                )
                return json.dumps(res, indent=2)
            finally:
                conn.close()

    return mcp
