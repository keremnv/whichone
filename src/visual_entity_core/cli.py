"""Direct low-level CLI (`vec`) for visual-entity-core."""

from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import closing
from pathlib import Path

from .agent_docs import AGENT_INSTRUCTIONS, SCHEMA_SUMMARY
from .episodes import derive_episodes_for_run
from .identity_query import (
    IdentityQuery,
    QueryVariant,
    apply_identity_query,
    run_identity_query,
    run_identity_query_variants,
)
from .inspect_obs import (
    DEFAULT_PAD_FRAC,
    DEFAULT_TILE_SIZE,
    InspectError,
    compare_observations,
    inspect_observation,
)
from .pipeline import classify_episode, ingest_from_adapter
from .process import AutoLinkPolicy, export_identities, process_runs
from .protocols import PolicyConfig
from .sql_query import (
    DEFAULT_MAX_ROWS,
    DEFAULT_TIMEOUT_S,
    ReadOnlyQueryError,
    execute_readonly_sql,
    format_table,
    inspect_schema,
)
from .store import (
    import_records_json,
    init_db,
    open_db,
    review_episode_link,
    seed_entity_from_episode,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="vec",
        description="Direct CLI for source-grounded, revisable persistent visual-entity memory.",
    )
    p.add_argument("--db", type=Path, required=True, help="Path to SQLite visual-memory database.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize SQLite database schema.")
    p_init.add_argument("--reset", action="store_true")

    p_ing = sub.add_parser(
        "ingest", help="Import Layer 1 records.json and optionally derive episodes."
    )
    p_ing.add_argument("--records", type=Path, required=True)
    p_ing.add_argument("--media", type=Path, default=None)
    p_ing.add_argument("--no-episodes", action="store_true")
    p_ing.add_argument("--gap-seconds", type=float, default=1.5)

    p_video = sub.add_parser("ingest-video", help="Track and ingest a local video using YOLOE.")
    p_video.add_argument("--media", type=Path, required=True)
    p_video.add_argument("--weights", type=Path, required=True)
    p_video.add_argument("--out-records", type=Path, required=True)
    p_video.add_argument("--prompt", default=None)
    p_video.add_argument("--conf", type=float, default=0.25)
    p_video.add_argument("--gap-seconds", type=float, default=1.5)

    p_der = sub.add_parser("derive-episodes", help="Derive appearance episodes for a run.")
    p_der.add_argument("--run-id", type=int, required=True)
    p_der.add_argument("--gap-seconds", type=float, default=1.5)
    p_der.add_argument("--gap-frames", type=int, default=None)
    p_der.add_argument("--fps", type=float, default=None)

    sub.add_parser("schema", help="Inspect tables, columns, views, and extensions (read-only).")
    sub.add_parser("instructions", help="Print agent epistemic instructions & schema summary.")

    p_sql = sub.add_parser("sql", help="Run a single strict read-only SELECT query.")
    p_sql.add_argument("--sql", type=str, default=None)
    p_sql.add_argument("--sql-file", type=Path, default=None)
    p_sql.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    p_sql.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    p_sql.add_argument("--format", choices=("table", "json"), default="table")

    p_insp = sub.add_parser(
        "inspect", help="Inspect one observation (crop/frame) or episode strip."
    )
    p_insp.add_argument("--obs", type=int, default=None)
    p_insp.add_argument("--episode", type=str, default=None)
    p_insp.add_argument("--view", choices=("crop", "frame", "strip"), default="crop")
    p_insp.add_argument("--pad", type=float, default=DEFAULT_PAD_FRAC)
    p_insp.add_argument("--max-frames", type=int, default=3)
    p_insp.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    p_insp.add_argument("--out", type=Path, required=True)

    p_cmp = sub.add_parser("compare", help="Build a labelled side-by-side contact sheet.")
    p_cmp.add_argument("--obs", type=int, nargs="*", default=None)
    p_cmp.add_argument("--episodes", type=str, nargs="*", default=None)
    p_cmp.add_argument("--pad", type=float, default=DEFAULT_PAD_FRAC)
    p_cmp.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    p_cmp.add_argument("--cols", type=int, default=3)
    p_cmp.add_argument("--out", type=Path, required=True)

    p_seed = sub.add_parser("seed", help="Seed a persistent entity from an episode.")
    p_seed.add_argument("--episode", type=str, required=True)
    p_seed.add_argument("--entity-id", type=str, default=None)
    p_seed.add_argument("--label", type=str, default=None)
    p_seed.add_argument("--status", choices=("accepted", "proposed"), default="accepted")

    p_cls = sub.add_parser("classify", help="Classify an episode via LiteLLM decision adapter.")
    p_cls.add_argument("--episode", type=str, required=True)
    p_cls.add_argument("--model", type=str, required=True)
    p_cls.add_argument("--mode", choices=("systemone", "vlm_structured"), default="systemone")
    p_cls.add_argument("--env-file", type=Path, default=None)
    p_cls.add_argument("--max-views", type=int, default=2)
    p_cls.add_argument("--with-context", action="store_true")
    p_cls.add_argument("--min-prob", type=float, default=0.60)
    p_cls.add_argument("--min-margin", type=float, default=0.15)
    p_cls.add_argument("--require-calibrated", action="store_true")

    p_query = sub.add_parser(
        "query-identity", help="Judge an episode from an identity query JSON file."
    )
    p_query.add_argument("--request", type=Path, required=True)
    p_query.add_argument("--model", required=True)
    p_query.add_argument("--mode", choices=("systemone", "vlm_structured"), default="systemone")
    p_query.add_argument("--env-file", type=Path, default=None)

    p_variants = sub.add_parser(
        "query-identity-variants",
        help="Judge one identity query under several evidence variants with identical images.",
    )
    p_variants.add_argument("--request", type=Path, required=True)
    p_variants.add_argument(
        "--variants",
        type=Path,
        required=True,
        help='JSON list of {"label": ..., "evidence": [...]} arms.',
    )
    p_variants.add_argument("--group-id", default=None)
    p_variants.add_argument("--model", required=True)
    p_variants.add_argument("--mode", choices=("systemone", "vlm_structured"), default="systemone")
    p_variants.add_argument("--env-file", type=Path, default=None)

    p_apply = sub.add_parser("apply-identity-match", help="Apply a recorded identity-query match.")
    p_apply.add_argument("--judgment-id", type=int, required=True)

    p_proc = sub.add_parser(
        "process-run",
        help="Unattended System-One-only linking of every pending episode in the given runs.",
    )
    p_proc.add_argument("--run-id", type=int, action="append", required=True)
    p_proc.add_argument("--model", type=str, required=True)
    p_proc.add_argument("--mode", choices=("systemone", "vlm_structured"), default="systemone")
    p_proc.add_argument("--env-file", type=Path, default=None)
    p_proc.add_argument("--max-candidates", type=int, default=6)
    p_proc.add_argument("--max-views", type=int, default=2)
    p_proc.add_argument("--min-obs", type=int, default=3)
    p_proc.add_argument("--link-min-prob", type=float, default=0.85)
    p_proc.add_argument("--link-min-margin", type=float, default=0.30)
    p_proc.add_argument("--new-min-prob", type=float, default=0.60)
    p_proc.add_argument("--new-min-margin", type=float, default=0.15)
    p_proc.add_argument("--allow-uncalibrated", action="store_true")
    p_proc.add_argument("--no-class-filter", action="store_true")
    p_proc.add_argument("--with-context", action="store_true")
    p_proc.add_argument("--max-decisions", type=int, default=None)
    p_proc.add_argument("--max-cost-usd", type=float, default=None)

    p_exp = sub.add_parser("export", help="Export per-observation resolved identities as JSON.")
    p_exp.add_argument("--run-id", type=int, action="append", required=True)
    p_exp.add_argument("--out", type=Path, required=True)

    p_rev = sub.add_parser("review", help="Accept or reject a proposed episode link.")
    p_rev.add_argument("--link-id", type=int, required=True)
    p_rev.add_argument("--decision", choices=("accept", "reject"), required=True)
    p_rev.add_argument("--reviewer", type=str, default="human")
    p_rev.add_argument("--reason", type=str, default=None)

    p_mcp = sub.add_parser("mcp", help="Serve this DB over MCP (read-only by default).")
    p_mcp.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    p_mcp.add_argument("--host", type=str, default="127.0.0.1")
    p_mcp.add_argument("--port", type=int, default=8000)
    p_mcp.add_argument("--allow-review", action="store_true")
    p_mcp.add_argument("--identity-model", help="Enable identity queries with this model.")
    p_mcp.add_argument(
        "--identity-mode", choices=("systemone", "vlm_structured"), default="systemone"
    )
    p_mcp.add_argument("--identity-env-file", type=Path, default=None)
    p_mcp.add_argument("--allow-identity-apply", action="store_true")

    args = p.parse_args(argv)
    try:
        if args.cmd == "init":
            conn = init_db(args.db, reset=args.reset)
            conn.close()
            print(json.dumps({"db_path": str(args.db), "status": "initialized"}, indent=2))
            return 0
        if args.cmd == "ingest":
            conn = init_db(args.db, reset=False)
            try:
                imp = import_records_json(conn, args.records, media_path=args.media)
                ep = None
                if not args.no_episodes:
                    ep = derive_episodes_for_run(
                        conn, run_id=int(imp["run_id"]), gap_seconds=args.gap_seconds
                    )
                print(json.dumps({"import": imp, "episodes": ep}, indent=2))
                return 0
            finally:
                conn.close()
        if args.cmd == "ingest-video":
            from .adapters.yoloe_adapter import YOLOEAdapter

            for path in (args.media, args.weights):
                if not path.is_file():
                    raise ValueError(f"Input file not found: {path}")
                if path.resolve() == args.db.resolve():
                    raise ValueError("Choose a database path distinct from the input files.")
            if args.out_records.exists() or args.out_records.resolve() == args.db.resolve():
                raise ValueError("Choose a new output path for the tracker records.")
            if not 0 <= args.conf <= 1:
                raise ValueError("--conf must be a number between 0 and 1.")
            if not math.isfinite(args.gap_seconds) or args.gap_seconds <= 0:
                raise ValueError("--gap-seconds must be a positive finite number.")
            with closing(init_db(args.db)) as conn:
                res = ingest_from_adapter(
                    conn,
                    adapter=YOLOEAdapter(weights_path=args.weights),
                    media_path=args.media,
                    out_records_json=args.out_records,
                    prompt=args.prompt,
                    conf=args.conf,
                    gap_seconds=args.gap_seconds,
                )
            print(json.dumps(res, indent=2))
            return 0
        if args.cmd == "derive-episodes":
            conn = open_db(args.db)
            try:
                res = derive_episodes_for_run(
                    conn,
                    run_id=args.run_id,
                    gap_seconds=args.gap_seconds,
                    gap_frames=args.gap_frames,
                    fps_override=args.fps,
                )
                print(json.dumps(res, indent=2))
                return 0
            finally:
                conn.close()
        if args.cmd == "schema":
            print(json.dumps(inspect_schema(args.db), indent=2))
            return 0
        if args.cmd == "instructions":
            print(f"{AGENT_INSTRUCTIONS}\n\n{SCHEMA_SUMMARY}")
            return 0
        if args.cmd == "sql":
            sql = args.sql
            if args.sql_file is not None:
                sql = args.sql_file.read_text(encoding="utf-8")
            if not sql:
                raise ReadOnlyQueryError("Provide --sql or --sql-file.")
            res = execute_readonly_sql(args.db, sql, max_rows=args.max_rows, timeout_s=args.timeout)
            print(json.dumps(res, indent=2) if args.format == "json" else format_table(res))
            return 0
        if args.cmd == "inspect":
            res = inspect_observation(
                args.db,
                obs_id=args.obs,
                episode_id=args.episode,
                view=args.view,
                pad_frac=args.pad,
                max_frames=args.max_frames,
                tile_size=args.tile_size,
                out_path=args.out,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.cmd == "compare":
            res = compare_observations(
                args.db,
                obs_ids=args.obs,
                episode_ids=args.episodes,
                pad_frac=args.pad,
                tile_size=args.tile_size,
                cols=args.cols,
                out_path=args.out,
            )
            print(json.dumps(res, indent=2))
            return 0
        if args.cmd == "seed":
            conn = open_db(args.db)
            try:
                res = seed_entity_from_episode(
                    conn,
                    episode_id=args.episode,
                    entity_id=args.entity_id,
                    label=args.label,
                    status=args.status,
                )
                print(json.dumps(res, indent=2))
                return 0
            finally:
                conn.close()
        if args.cmd == "classify":
            from .adapters.litellm_decision import LiteLLMDecisionAdapter

            adapter = LiteLLMDecisionAdapter(
                model=args.model, mode=args.mode, env_file=args.env_file
            )
            policy = PolicyConfig(
                min_prob=args.min_prob,
                min_margin=args.min_margin,
                require_calibrated=args.require_calibrated,
            )
            conn = open_db(args.db)
            try:
                res = classify_episode(
                    conn,
                    episode_id=args.episode,
                    decision_adapter=adapter,
                    policy=policy,
                    max_views=args.max_views,
                    with_context=args.with_context,
                )
                print(json.dumps(res, indent=2))
                return 0
            finally:
                conn.close()
        if args.cmd == "query-identity-variants":
            if not args.db.is_file():
                raise ValueError("Initialize the visual-entity database first.")
            from .adapters.litellm_decision import LiteLLMDecisionAdapter

            request = IdentityQuery.from_dict(json.loads(args.request.read_text(encoding="utf-8")))
            raw_variants = json.loads(args.variants.read_text(encoding="utf-8"))
            if not isinstance(raw_variants, list):
                raise ValueError("The variants file must contain a JSON list.")
            variants = [QueryVariant.from_dict(item) for item in raw_variants]
            adapter = LiteLLMDecisionAdapter(
                model=args.model, mode=args.mode, env_file=args.env_file
            )
            with closing(open_db(args.db)) as conn:
                res = run_identity_query_variants(
                    conn, request, variants, decision_adapter=adapter, group_id=args.group_id
                )
            print(json.dumps(res, indent=2))
            return 0
        if args.cmd in ("query-identity", "apply-identity-match"):
            if not args.db.is_file():
                raise ValueError("Initialize the visual-entity database first.")
            with closing(open_db(args.db)) as conn:
                if args.cmd == "query-identity":
                    from .adapters.litellm_decision import LiteLLMDecisionAdapter

                    request = IdentityQuery.from_dict(
                        json.loads(args.request.read_text(encoding="utf-8"))
                    )
                    adapter = LiteLLMDecisionAdapter(
                        model=args.model, mode=args.mode, env_file=args.env_file
                    )
                    res = run_identity_query(conn, request, decision_adapter=adapter)
                else:
                    res = apply_identity_query(conn, args.judgment_id)
            print(json.dumps(res, indent=2))
            return 0
        if args.cmd == "process-run":
            from .adapters.litellm_decision import LiteLLMDecisionAdapter

            adapter = LiteLLMDecisionAdapter(
                model=args.model, mode=args.mode, env_file=args.env_file
            )
            policy = AutoLinkPolicy(
                link_min_prob=args.link_min_prob,
                link_min_margin=args.link_min_margin,
                new_min_prob=args.new_min_prob,
                new_min_margin=args.new_min_margin,
                require_calibrated=not args.allow_uncalibrated,
            )
            conn = open_db(args.db)
            try:
                res = process_runs(
                    conn,
                    run_ids=args.run_id,
                    decision_adapter=adapter,
                    policy=policy,
                    max_candidates=args.max_candidates,
                    max_views=args.max_views,
                    min_obs=args.min_obs,
                    use_class_filter=not args.no_class_filter,
                    with_context=args.with_context,
                    max_decisions=args.max_decisions,
                    max_cost_usd=args.max_cost_usd,
                )
                print(json.dumps(res, indent=2))
                return 0
            finally:
                conn.close()
        if args.cmd == "export":
            conn = open_db(args.db)
            try:
                rows = export_identities(conn, args.run_id)
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(rows), encoding="utf-8")
                n_ids = len({r["identity"] for r in rows})
                print(json.dumps({"out": str(args.out), "rows": len(rows), "identities": n_ids}))
                return 0
            finally:
                conn.close()
        if args.cmd == "review":
            conn = open_db(args.db)
            try:
                res = review_episode_link(
                    conn,
                    episode_link_id=args.link_id,
                    decision=args.decision,
                    reviewer=args.reviewer,
                    reason=args.reason,
                )
                print(json.dumps(res, indent=2))
                return 0
            finally:
                conn.close()
        if args.cmd == "mcp":
            from .adapters.litellm_decision import LiteLLMDecisionAdapter
            from .mcp_server import create_mcp_server

            adapter = None
            if args.identity_model:
                adapter = LiteLLMDecisionAdapter(
                    model=args.identity_model,
                    mode=args.identity_mode,
                    env_file=args.identity_env_file,
                )
            server = create_mcp_server(
                args.db,
                allow_review=args.allow_review,
                decision_adapter=adapter,
                allow_identity_apply=args.allow_identity_apply,
            )
            if args.transport == "streamable-http":
                server.run(transport="streamable-http", host=args.host, port=args.port)
            else:
                server.run(transport="stdio")
            return 0
    except (ReadOnlyQueryError, InspectError, ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
