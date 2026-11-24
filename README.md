# visual-entity-core

Source-grounded, revisable persistent visual-entity memory over ordinary SQLite (`MIT` licence; temporary working name).

## Architecture

- **Core (`Pillow` + Python stdlib + `ffmpeg` for video decode):**
  1. **Ingestion + Tracking + Episodes:** Detector-neutral Layer 1 SQLite store (`runs`, `native_tracks`, `observations`), FPS-calibrated `ShortBufferTracker`, and deterministic M09 visibility-gap `appearance_episodes`.
  2. **Revisable Epistemic Layer 2:** Strict isolation between `accepted`, `proposed`, `rejected`, and `superseded` episode links; raw calibration outputs preserved (`choice`, `probabilities_json`, `choice_confidence`, `any_match_noul`, `calibrated`); full `review_events` audit trail; first-class additive extension hook (`apply_extension`).
  3. **Strict Read-Only SQL (`sql_query` / `vec sql`):** URI `?mode=ro`, `PRAGMA query_only=ON`, SQLite authorizer whitelist, single-statement execution, row/timeout guards.
  4. **Targeted Read-Only Visual Inspection (`inspect_obs` / `vec inspect` & `vec compare`):** Extracts padded crops, epistemically color-coded full frames, episode strips, and side-by-side contact sheets directly from raw source video without mutating the DB.
  5. **Pluggable Protocols:** `PerceptionAdapter` (plus stdlib `RemotePerceptionAdapter`), `DecisionModelAdapter`, and `CandidateRetriever` (defaulting to `ExhaustiveSQLRetriever`).

- **Optional Extras:**
  - `.[mcp]` — Thin read-only-by-default MCP server (`stdio` and `streamable-http`) exposing `get_schema`, `run_sql_query`, `inspect_observation`, `compare_observations` (native `ImageContent` with hard caps), and opt-in `--allow-review`.
  - `.[decision]` — `LiteLLMDecisionAdapter` supporting both native typed-choice decision models (`litellm.systemone`) and structured-output VLM fallback (`litellm.completion`).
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
