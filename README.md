# visual-entity-core

Source-grounded, revisable persistent visual-entity memory over ordinary SQLite (`MIT` licence; temporary working name).

> **Status (`2026-11-24`, v0.1.2 prototype):** Core storage, episode derivation, strict read-only SQL, targeted pixel inspection (`crop`/`frame`/`strip`/`compare`), MCP (`stdio` verified end-to-end), `[decision]` (`litellm.systemone` + `vlm_structured`), and `[yoloe]` local CPU ingestion are implemented and tested (`11/11` tests passing). Unattended multi-episode `process-run` linking and autonomous System One ↔ System Two link-lifecycle semantics are currently under architectural design before v0.2.

## Architecture

- **Core (`Pillow` + Python stdlib + `ffmpeg` for video decode):**
  1. **Ingestion + Tracking + Episodes:** Detector-neutral Layer 1 SQLite store (`runs`, `native_tracks`, `observations` with `class_name` and `timestamp_s`), FPS-calibrated `ShortBufferTracker`, and deterministic M09 visibility-gap `appearance_episodes`.
  2. **Revisable Epistemic Layer 2:** Strict separation between immutable Layer 1 observations and revisable Layer 2 identity hypotheses (`entities`, `entity_episode_links`, `identity_judgments`, `judgment_episode_context`, `review_events`); preserves raw model calibration outputs (`choice`, `probabilities_json`, `choice_confidence`, `any_match_noul`, `calibrated`); first-class additive schema extension hook (`apply_extension` + `schema_extensions`).
  3. **Strict Read-Only SQL (`sql_query` / `vec sql`):** URI `?mode=ro`, `PRAGMA query_only=ON`, SQLite authorizer whitelist, single-statement execution, row/timeout guards, and `inspect_schema()` returning table/view definitions, `row_counts`, and the `runs` inventory. Includes 7 zero-mutation read-only SQL views:
     - `v_episode_summary`, `v_native_track_episodes`, `v_entity_trusted_timeline`,
     - `v_episode_gaps`, `v_episode_concurrent_overlaps`,
     - `v_episode_spatial_contacts` (deterministic frame-level bbox intersection),
     - `v_episode_judgments_audit` (single-query audit uniting judgments, context, current link status, and latest review transition).
  4. **Targeted Read-Only Visual Inspection (`inspect_obs` / `vec inspect` & `vec compare`):** Extracts padded crops, epistemically color-coded full frames, episode strips, and side-by-side contact sheets directly from raw source video (preferring clean `ffmpeg` decode over detector overlay keyframes) without mutating the DB.
  5. **Pluggable Protocols:** `PerceptionAdapter` (plus stdlib `RemotePerceptionAdapter`), `DecisionModelAdapter`, and `CandidateRetriever` (defaulting to `ExhaustiveSQLRetriever`).

- **Optional Extras:**
  - `.[mcp]` — Thin read-only-by-default MCP server (`mcp 2.x` `MCPServer` / `1.x` `FastMCP`, supporting `stdio` and `streamable-http`) exposing `get_agent_instructions`, `get_schema`, `run_sql_query`, `inspect_observation`, `compare_observations` (native `ImageContent` with hard row/tile/panel caps), and opt-in `--allow-review`.
  - `.[decision]` — Provider-neutral `LiteLLMDecisionAdapter` supporting both native calibrated typed-choice decision models (`mode="systemone"` via `litellm.systemone`, with TypeSafe Jev as the default model and verified compatibility with OpenAI `gpt-6-luna-decisions`, Perplexity `pplx-decider`, and Cloudflare `clef`) and structured-output VLM fallback (`mode="vlm_structured"`, `max_tokens=512` default, `calibrated=False`).
  - `.[yoloe]` — Local open-vocabulary YOLOE-26 plugin (**opt-in `AGPL-3.0`** due to `ultralytics`).

## Quickstart

```bash
pip install -e ".[dev,mcp,decision]"
vec --db memory.sqlite3 init
vec --db memory.sqlite3 ingest --records records.json --media video.mp4
vec --db memory.sqlite3 schema
vec --db memory.sqlite3 sql --sql "SELECT * FROM v_episode_summary LIMIT 10"
vec --db memory.sqlite3 inspect --episode ep_r1_t1_000_... --view strip --out strip.png
vec --db memory.sqlite3 mcp --transport stdio
```

## Verification

```bash
ruff format --check src tests
ruff check src tests
pytest -v
```
