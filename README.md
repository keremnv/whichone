# visual-entity-core

*Persistent, auditable object identity for AI agents, on plain SQLite.* (Working name.)

Trackers lose an object when it leaves the frame or changes appearance. Embedding search confuses look-alikes and
never says "it isn't here". This library turns tracker output into **persistent object identities** that an agent
(or an ordinary program) can search, steer, and audit:

- **Observations stay immutable; identity is a revisable hypothesis.** Every identity decision is recorded with the
  model's probabilities, the exact images and text it saw, and the policy that accepted or rejected it.
- **A visual decision model judges "same object or not", with a real "none" option and abstention.** A fail-closed
  gate turns confident answers into links and leaves the rest unlinked.
- **The caller can program each decision:** which candidates, which crops, and what text goes with them. Core
  records it all, and can re-run the same decision with different text on identical images to show what a claim
  changed.
- **Agents get read-only SQL, image inspection, and identity queries** through a CLI, Python, or MCP.

## What we found

All results are pre-registered or use official evaluators; full write-ups live in the research notes.

**1. It improves published trackers on TAO (official TETA evaluator, 822 held-out videos).** A training-free
re-linking layer over released tracker outputs, with its gate tuned only on a separate split:

| Base tracker | AssocA gain (95% CI) | vs. "link to most recent same-class track" rule |
|---|---:|---:|
| TETer-SwinL | +0.63 [+0.33, +0.91] | +0.40, CI excludes zero |
| MASA-GroundingDINO | +1.32 [+0.77, +1.80] | +0.71, CI excludes zero |

It makes about a third of the rule's false merges (233 vs 696 on TETer). Replacing the decision model with DINOv2
embedding similarity, tuned the same way, *lowers* MASA's AssocA (−1.6 to −2.7): the gain comes from the decision
model, not from appearance similarity.

**2. The decision model weighs what the caller says against what it sees** (70 look-alike product trials,
jev-1.14). Claims the images contradict are rejected. Claims the images cannot check move the decision in whichever
direction they point: a true stock record raised p(correct) by +0.10, a false one lowered it by 0.07. Core's strict
default gate kept wrong links at 0–2 either way.

**3. It recognises objects after they change, where tracking and embeddings fail** (55 real Perception Test videos,
the change itself cut out):

| Re-identified after the change | Folded clothes (19) | All 55 |
|---|---:|---:|
| ByteTrack + YOLOE (keeps the track ID) | 0 | 17 |
| DINOv2 embedding search (top match) | 9 | 40 |
| Decision model, images only (top choice) | **15** | **47** |

![Which one is the T-shirt that was folded?](docs/fold_demo.png)

*Frames from DeepMind's Perception Test (video_5521, CC BY 4.0). Every answer is read from recorded results.*

The open problem: telling "my shirt, folded" from "the other shirt" when mine is not in view. Rejection of
look-alikes is the weak spot for every method we tried.

## Quickstart

```bash
pip install -e ".[dev,mcp,decision]"
vec --db memory.sqlite3 init
vec --db memory.sqlite3 ingest --records records.json --media video.mp4   # any tracker's output
vec --db memory.sqlite3 sql --sql "SELECT * FROM v_episode_summary LIMIT 10"
vec --db memory.sqlite3 inspect --episode <episode_id> --view strip --out strip.png

# Link every pending episode unattended (strict gate, abstentions stay unlinked)
vec --db memory.sqlite3 process-run --run-id 1 --model openrouter/typesafe/jev-1.14 --max-cost-usd 0.50
vec --db memory.sqlite3 export --run-id 1 --out identities.json

# Agent access
vec --db memory.sqlite3 mcp --transport stdio --identity-model openrouter/typesafe/jev-1.14
```

## How it works

| Layer | Contents | Mutability |
|---|---|---|
| 1 Observed | `runs`, `native_tracks`, `observations` (boxes, class hints, timestamps) | immutable |
| 1.5 Derived | `appearance_episodes` (deterministic visibility-gap segmentation) | deterministic |
| 2 Hypotheses | `entities`, `entity_episode_links`, `identity_judgments`, `judgment_episode_context`, `review_events` | revisable, audited |

Read-only SQL views cover summaries, gaps, overlaps, spatial contacts, the trusted timeline, the judgment audit
(`v_episode_judgments_audit`) and paired comparisons (`v_identity_query_variants`). SQL runs on a read-only
connection with an authorizer whitelist and row/time limits.

**Decision models** plug in through `DecisionModelAdapter`. The bundled LiteLLM adapter supports calibrated
typed-choice decision models (`mode="systemone"`, e.g. jev-1.14) and any vision LLM with structured output
(`mode="vlm_structured"`, marked uncalibrated). **Perception** plugs in through `PerceptionAdapter` (bundled: a
generic HTTP adapter and an optional YOLOE extra, AGPL-3.0 via `ultralytics`).

## Identity queries

An identity query asks whether one episode matches any of the supplied historical entities, or none. The caller
controls the candidates, the crops shown for each, and any context:

```json
{
  "episode_id": "ep_...",
  "candidates": [{"entity_id": "ent_001", "obs_ids": [17, 20]}, {"entity_id": "ent_002"}],
  "context_fields": ["time", "position"],
  "evidence": [{"entity_id": "ent_001", "obs_ids": [19], "note": "White tape below the handle."}],
  "policy": {"min_prob": 0.85, "min_margin": 0.30}
}
```

```bash
vec --db memory.sqlite3 query-identity --request query.json --model "$DECISION_MODEL"
vec --db memory.sqlite3 apply-identity-match --judgment-id 42   # applying is a separate, explicit step
```

- Historical evidence must come from accepted episodes that precede the query; entities visible at the same time
  are excluded. Caller notes must cite source observations and are recorded verbatim.
- Outcomes are `match`, `no_match`, `abstained` and `no_candidates`; only `match` can be applied.

**Paired variants** re-run one decision with different caller evidence on byte-identical images (pinned crops and
candidate order, recorded image hashes), which is how the findings above were measured:

```bash
vec --db memory.sqlite3 query-identity-variants --request query.json --variants variants.json --model "$DECISION_MODEL"
vec --db memory.sqlite3 sql --sql "SELECT variant_label, choice, probabilities_json FROM v_identity_query_variants"
```

## Unattended linking policy

Episodes are processed causally. Candidates are entities with accepted history before the query, excluding anything
visible at the same time. No eligible candidate creates a new entity without a model call. Linking to an existing
entity needs p ≥ 0.85 and margin ≥ 0.30 (false merges are costly); a new entity needs p ≥ 0.60 and margin ≥ 0.15.
Everything else is an abstention: recorded, never added to the trusted gallery. Budget guards stop on decision
count, cost, or repeated adapter errors.

## Development

```bash
ruff format --check src tests && ruff check src tests && pytest -q
```

## License

MIT. The optional `[yoloe]` extra depends on `ultralytics` (AGPL-3.0).
