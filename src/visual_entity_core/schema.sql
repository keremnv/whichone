-- visual-entity-core v1 SQLite schema.
--
-- Three strictly separated epistemic layers:
--   Layer 1   (OBSERVED, immutable) : runs, native_tracks, observations
--   Layer 1.5 (DERIVED, repeatable) : appearance_episodes, episode_observations + SQL views
--   Layer 2   (REVISABLE HYPOTHESES): entities, entity_episode_links, identity_judgments,
--                                     judgment_episode_context, review_events
--   Extensions ledger               : schema_extensions
--
-- Core identity invariant:
--   native tracker track (native_tracks)
--     != derived appearance episode (appearance_episodes)
--     != persistent physical entity (entities)
--
-- Provisional isolation invariant:
--   status = 'proposed' links NEVER pollute trusted ('accepted') entity timelines or
--   candidate galleries.

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------------
-- Additive schema extension ledger
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS schema_extensions (
    extension_name TEXT PRIMARY KEY,
    applied_utc    TEXT NOT NULL,
    sha256         TEXT NOT NULL,
    notes          TEXT
);

-- ---------------------------------------------------------------------------
-- Layer 1: Observed perception records (detector-neutral, immutable)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS runs (
    run_id           INTEGER PRIMARY KEY,
    source_json_path TEXT    NOT NULL UNIQUE,
    media_kind       TEXT    NOT NULL CHECK (media_kind IN ('image', 'video')),
    media_name       TEXT    NOT NULL,
    media_path       TEXT,
    media_width      INTEGER,
    media_height     INTEGER,
    media_fps        REAL,
    overlay_path     TEXT,
    model            TEXT    NOT NULL,
    prompt           TEXT    NOT NULL,
    api_file_id      TEXT,
    outcome          TEXT    NOT NULL,
    timestamp_utc    TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS native_tracks (
    track_pk        INTEGER PRIMARY KEY,
    run_id          INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    native_track_id TEXT    NOT NULL,
    UNIQUE (run_id, native_track_id)
);

CREATE TABLE IF NOT EXISTS observations (
    obs_id         INTEGER PRIMARY KEY,
    run_id         INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    track_pk       INTEGER NOT NULL REFERENCES native_tracks(track_pk) ON DELETE CASCADE,
    obs_index      INTEGER NOT NULL,
    frame_index    INTEGER, -- NULL for still images; 0-based frame index for video
    timestamp_s    REAL,    -- Exact or derived timestamp in seconds (NULL if still/unknown)
    class_name     TEXT,    -- Detector-emitted class/prompt label (noisy hint for PF models)
    bbox_x1        REAL    NOT NULL,
    bbox_y1        REAL    NOT NULL,
    bbox_x2        REAL    NOT NULL,
    bbox_y2        REAL    NOT NULL,
    confidence     REAL,
    mask_encoding  TEXT,
    mask_width     INTEGER,
    mask_height    INTEGER,
    mask_file_path TEXT,
    mask_json_ref  TEXT    NOT NULL,
    keyframe_path  TEXT,
    crop_path      TEXT,
    UNIQUE (run_id, obs_index)
);

CREATE INDEX IF NOT EXISTS idx_observations_run_frame
    ON observations (run_id, frame_index);

CREATE INDEX IF NOT EXISTS idx_observations_track_frame
    ON observations (track_pk, frame_index);

CREATE INDEX IF NOT EXISTS idx_observations_class
    ON observations (run_id, class_name);

-- ---------------------------------------------------------------------------
-- Layer 1.5: Derived appearance episodes (deterministic, provenance-preserving)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS appearance_episodes (
    episode_id             TEXT    PRIMARY KEY,
    run_id                 INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    track_pk               INTEGER NOT NULL REFERENCES native_tracks(track_pk) ON DELETE CASCADE,
    episode_index          INTEGER NOT NULL,
    start_frame            INTEGER,
    end_frame              INTEGER,
    start_timestamp_s      REAL,
    end_timestamp_s        REAL,
    obs_count              INTEGER NOT NULL,
    derivation_method      TEXT    NOT NULL,
    derivation_params_json TEXT    NOT NULL,
    created_utc            TEXT    NOT NULL,
    UNIQUE (track_pk, episode_index, derivation_method, derivation_params_json)
);

CREATE INDEX IF NOT EXISTS idx_episodes_run_frames
    ON appearance_episodes (run_id, start_frame, end_frame);

CREATE INDEX IF NOT EXISTS idx_episodes_track
    ON appearance_episodes (track_pk, episode_index);

CREATE TABLE IF NOT EXISTS episode_observations (
    episode_id TEXT    NOT NULL REFERENCES appearance_episodes(episode_id) ON DELETE CASCADE,
    obs_id     INTEGER NOT NULL REFERENCES observations(obs_id) ON DELETE CASCADE,
    PRIMARY KEY (episode_id, obs_id)
);

CREATE INDEX IF NOT EXISTS idx_episode_obs_obs
    ON episode_observations (obs_id);

-- ---------------------------------------------------------------------------
-- Layer 2: Persistent visual entities, revisable links, and model judgments
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS entities (
    entity_id   TEXT PRIMARY KEY,
    label       TEXT,
    notes       TEXT,
    created_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS entity_episode_links (
    episode_link_id INTEGER PRIMARY KEY,
    entity_id       TEXT    NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
    episode_id      TEXT    NOT NULL REFERENCES appearance_episodes(episode_id) ON DELETE CASCADE,
    status          TEXT    NOT NULL CHECK (status IN ('proposed', 'accepted', 'rejected', 'superseded')),
    confidence      REAL,
    source          TEXT    NOT NULL,
    reason          TEXT,
    created_utc     TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_entity_ep_links_episode
    ON entity_episode_links (episode_id, status);

CREATE INDEX IF NOT EXISTS idx_entity_ep_links_entity
    ON entity_episode_links (entity_id, status);

CREATE TABLE IF NOT EXISTS identity_judgments (
    judgment_id             INTEGER PRIMARY KEY,
    query_track_pk          INTEGER NOT NULL REFERENCES native_tracks(track_pk) ON DELETE CASCADE,
    query_obs_ids_json      TEXT    NOT NULL,
    candidate_entities_json TEXT    NOT NULL,
    request_format          TEXT    NOT NULL,
    requested_model         TEXT    NOT NULL,
    returned_model          TEXT,
    returned_provider       TEXT,
    adapter_version         TEXT,
    choice                  TEXT    NOT NULL,
    chosen_entity_id        TEXT    REFERENCES entities(entity_id),
    probabilities_json      TEXT    NOT NULL,
    choice_confidence       REAL,
    any_match_noul          REAL,
    calibrated              INTEGER NOT NULL DEFAULT 1 CHECK (calibrated IN (0, 1)),
    policy_outcome          TEXT    NOT NULL CHECK (
        policy_outcome IN (
            'proposed_link', 'new_entity_proposed', 'uncertain_unlinked',
            'auto_linked', 'auto_new_entity'
        )
    ),
    latency_ms              REAL,
    input_tokens            INTEGER,
    output_tokens           INTEGER,
    cost_usd                REAL,
    created_utc             TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_identity_judgments_track
    ON identity_judgments (query_track_pk, created_utc);

CREATE TABLE IF NOT EXISTS judgment_episode_context (
    judgment_id             INTEGER PRIMARY KEY REFERENCES identity_judgments(judgment_id) ON DELETE CASCADE,
    query_episode_id        TEXT    NOT NULL REFERENCES appearance_episodes(episode_id) ON DELETE CASCADE,
    episode_link_id         INTEGER REFERENCES entity_episode_links(episode_link_id),
    candidate_episodes_json TEXT    NOT NULL,
    questions_json          TEXT,
    prompt_context_json     TEXT
);

CREATE INDEX IF NOT EXISTS idx_judgment_ep_ctx_episode
    ON judgment_episode_context (query_episode_id);

CREATE TABLE IF NOT EXISTS review_events (
    review_id       INTEGER PRIMARY KEY,
    episode_link_id INTEGER NOT NULL REFERENCES entity_episode_links(episode_link_id) ON DELETE CASCADE,
    old_status      TEXT    NOT NULL,
    new_status      TEXT    NOT NULL,
    reviewer        TEXT    NOT NULL,
    reason          TEXT,
    created_utc     TEXT    NOT NULL
);

-- ---------------------------------------------------------------------------
-- Read-only derived SQL views (zero identity assumptions unless explicitly marked)
-- ---------------------------------------------------------------------------

CREATE VIEW IF NOT EXISTS v_episode_summary AS
SELECT
    ep.episode_id,
    ep.run_id,
    r.media_name,
    r.model,
    r.prompt,
    ep.track_pk,
    t.native_track_id,
    ep.episode_index,
    ep.start_frame,
    ep.end_frame,
    ROUND(ep.start_timestamp_s, 3) AS start_timestamp_s,
    ROUND(ep.end_timestamp_s, 3) AS end_timestamp_s,
    ep.obs_count,
    (
        SELECT o2.class_name
        FROM episode_observations eo2
        JOIN observations o2 ON o2.obs_id = eo2.obs_id
        WHERE eo2.episode_id = ep.episode_id AND o2.class_name IS NOT NULL
        GROUP BY o2.class_name
        ORDER BY COUNT(*) DESC, o2.class_name ASC
        LIMIT 1
    ) AS dominant_class,
    ROUND(MIN(o.confidence), 4) AS min_conf,
    ROUND(AVG(o.confidence), 4) AS mean_conf,
    ROUND(AVG((o.bbox_x1 + o.bbox_x2) / 2.0 / NULLIF(r.media_width, 0)), 3) AS mean_cx_norm,
    ROUND(AVG((o.bbox_y1 + o.bbox_y2) / 2.0 / NULLIF(r.media_height, 0)), 3) AS mean_cy_norm,
    ROUND(AVG(MIN(o.bbox_x2 - o.bbox_x1, o.bbox_y2 - o.bbox_y1)), 1) AS mean_min_side_px,
    ep.derivation_method,
    (
        SELECT COUNT(*)
        FROM entity_episode_links l
        WHERE l.episode_id = ep.episode_id AND l.status = 'accepted'
    ) AS accepted_entity_links,
    (
        SELECT COUNT(*)
        FROM entity_episode_links l
        WHERE l.episode_id = ep.episode_id AND l.status = 'proposed'
    ) AS proposed_entity_links,
    (
        SELECT GROUP_CONCAT(l.entity_id, ',')
        FROM entity_episode_links l
        WHERE l.episode_id = ep.episode_id AND l.status = 'accepted'
    ) AS accepted_entity_ids
FROM appearance_episodes ep
JOIN runs r ON r.run_id = ep.run_id
JOIN native_tracks t ON t.track_pk = ep.track_pk
LEFT JOIN episode_observations eo ON eo.episode_id = ep.episode_id
LEFT JOIN observations o ON o.obs_id = eo.obs_id
GROUP BY ep.episode_id;

CREATE VIEW IF NOT EXISTS v_native_track_episodes AS
SELECT
    t.track_pk,
    t.run_id,
    r.media_name,
    r.model,
    r.prompt,
    t.native_track_id,
    COUNT(DISTINCT ep.episode_id) AS episode_count,
    MIN(ep.start_frame) AS track_first_frame,
    MAX(ep.end_frame) AS track_last_frame,
    SUM(ep.obs_count) AS total_episode_obs,
    COUNT(DISTINCT CASE WHEN l.status = 'accepted' THEN l.entity_id END) AS distinct_accepted_entities,
    GROUP_CONCAT(DISTINCT CASE WHEN l.status = 'accepted' THEN l.entity_id END) AS accepted_entity_ids
FROM native_tracks t
JOIN runs r ON r.run_id = t.run_id
LEFT JOIN appearance_episodes ep ON ep.track_pk = t.track_pk
LEFT JOIN entity_episode_links l ON l.episode_id = ep.episode_id
GROUP BY t.track_pk;

CREATE VIEW IF NOT EXISTS v_entity_trusted_timeline AS
SELECT
    e.entity_id,
    e.label,
    l.episode_link_id,
    l.status AS link_status,
    l.source AS link_source,
    l.confidence AS link_confidence,
    ep.episode_id,
    ep.run_id,
    r.media_name,
    t.native_track_id,
    ep.episode_index,
    ep.start_frame,
    ep.end_frame,
    ROUND(ep.start_timestamp_s, 3) AS start_timestamp_s,
    ROUND(ep.end_timestamp_s, 3) AS end_timestamp_s,
    ep.obs_count
FROM entities e
JOIN entity_episode_links l ON l.entity_id = e.entity_id AND l.status = 'accepted'
JOIN appearance_episodes ep ON ep.episode_id = l.episode_id
JOIN native_tracks t ON t.track_pk = ep.track_pk
JOIN runs r ON r.run_id = ep.run_id
ORDER BY e.entity_id, COALESCE(ep.start_frame, -1), ep.episode_id;

CREATE VIEW IF NOT EXISTS v_episode_gaps AS
SELECT
    ep.episode_id,
    ep.run_id,
    r.media_name,
    ep.track_pk,
    t.native_track_id,
    ep.episode_index,
    LAG(ep.episode_id) OVER (PARTITION BY ep.track_pk ORDER BY ep.episode_index) AS prev_episode_id,
    LAG(ep.end_frame) OVER (PARTITION BY ep.track_pk ORDER BY ep.episode_index) AS prev_end_frame,
    ep.start_frame,
    CASE
        WHEN LAG(ep.end_frame) OVER (PARTITION BY ep.track_pk ORDER BY ep.episode_index) IS NOT NULL
         AND ep.start_frame IS NOT NULL
        THEN ep.start_frame - LAG(ep.end_frame) OVER (PARTITION BY ep.track_pk ORDER BY ep.episode_index)
        ELSE NULL
    END AS gap_frames,
    CASE
        WHEN LAG(ep.end_timestamp_s) OVER (PARTITION BY ep.track_pk ORDER BY ep.episode_index) IS NOT NULL
         AND ep.start_timestamp_s IS NOT NULL
        THEN ROUND(
            ep.start_timestamp_s - LAG(ep.end_timestamp_s) OVER (PARTITION BY ep.track_pk ORDER BY ep.episode_index),
            3
        )
        ELSE NULL
    END AS gap_seconds
FROM appearance_episodes ep
JOIN native_tracks t ON t.track_pk = ep.track_pk
JOIN runs r ON r.run_id = ep.run_id;

CREATE VIEW IF NOT EXISTS v_episode_concurrent_overlaps AS
SELECT
    a.run_id,
    r.media_name,
    a.episode_id AS episode_id_a,
    b.episode_id AS episode_id_b,
    MAX(a.start_frame, b.start_frame) AS overlap_start_frame,
    MIN(a.end_frame, b.end_frame) AS overlap_end_frame,
    (MIN(a.end_frame, b.end_frame) - MAX(a.start_frame, b.start_frame) + 1) AS overlap_span_frames
FROM appearance_episodes a
JOIN appearance_episodes b
  ON a.run_id = b.run_id
 AND a.episode_id < b.episode_id
 AND a.start_frame IS NOT NULL AND a.end_frame IS NOT NULL
 AND b.start_frame IS NOT NULL AND b.end_frame IS NOT NULL
 AND a.start_frame <= b.end_frame
 AND b.start_frame <= a.end_frame
JOIN runs r ON r.run_id = a.run_id;

-- Pure Layer 1.5 deterministic bbox-intersection contact view: lets SQL agents filter
-- candidate multi-object interactions (e.g. person <-> bag / cup) without an event table.
CREATE VIEW IF NOT EXISTS v_episode_spatial_contacts AS
SELECT
    oa.run_id,
    r.media_name,
    eoa.episode_id AS episode_id_a,
    eob.episode_id AS episode_id_b,
    oa.class_name AS class_a,
    ob.class_name AS class_b,
    COUNT(*) AS contact_frames,
    MIN(oa.frame_index) AS first_contact_frame,
    MAX(oa.frame_index) AS last_contact_frame,
    ROUND(MIN(oa.timestamp_s), 3) AS first_contact_s,
    ROUND(MAX(oa.timestamp_s), 3) AS last_contact_s
FROM observations oa
JOIN observations ob
  ON oa.run_id = ob.run_id
 AND oa.frame_index IS NOT NULL
 AND oa.frame_index = ob.frame_index
 AND oa.obs_id < ob.obs_id
 AND oa.bbox_x1 < ob.bbox_x2
 AND oa.bbox_x2 > ob.bbox_x1
 AND oa.bbox_y1 < ob.bbox_y2
 AND oa.bbox_y2 > ob.bbox_y1
JOIN episode_observations eoa ON eoa.obs_id = oa.obs_id
JOIN episode_observations eob ON eob.obs_id = ob.obs_id
JOIN runs r ON r.run_id = oa.run_id
WHERE eoa.episode_id < eob.episode_id
GROUP BY oa.run_id, eoa.episode_id, eob.episode_id;

-- Single-query Layer 2 audit view uniting identity_judgments, episode context, current
-- link status, and latest review transition (eliminates fragile 4-table manual joins).
CREATE VIEW IF NOT EXISTS v_episode_judgments_audit AS
SELECT
    j.judgment_id,
    jc.query_episode_id,
    ep.run_id,
    r.media_name,
    ep.start_frame,
    ep.end_frame,
    ROUND(ep.start_timestamp_s, 3) AS start_timestamp_s,
    ROUND(ep.end_timestamp_s, 3) AS end_timestamp_s,
    j.requested_model,
    j.returned_model,
    j.calibrated,
    j.choice,
    j.chosen_entity_id,
    j.probabilities_json,
    j.choice_confidence,
    j.any_match_noul,
    j.policy_outcome,
    jc.episode_link_id,
    l.entity_id AS linked_entity_id,
    l.status AS current_link_status,
    l.source AS link_source,
    (
        SELECT rev.old_status || '->' || rev.new_status
        FROM review_events rev
        WHERE rev.episode_link_id = jc.episode_link_id
        ORDER BY rev.review_id DESC
        LIMIT 1
    ) AS latest_review_transition,
    (
        SELECT GROUP_CONCAT(la.entity_id, ',')
        FROM entity_episode_links la
        WHERE la.episode_id = jc.query_episode_id AND la.status = 'accepted'
    ) AS current_accepted_entity_ids,
    j.cost_usd,
    j.latency_ms
FROM identity_judgments j
JOIN judgment_episode_context jc ON jc.judgment_id = j.judgment_id
JOIN appearance_episodes ep ON ep.episode_id = jc.query_episode_id
JOIN runs r ON r.run_id = ep.run_id
LEFT JOIN entity_episode_links l ON l.episode_link_id = jc.episode_link_id;

-- Paired identity-query arms: one row per judgment that run_identity_query_variants tagged.
-- Arms of one group share the query crop, candidate crops and candidate order; compare
-- input_image_sha256 across a group to confirm the pixels were identical.
CREATE VIEW IF NOT EXISTS v_identity_query_variants AS
SELECT
    json_extract(jc.prompt_context_json, '$.identity_query.variant.group_id') AS variant_group,
    json_extract(jc.prompt_context_json, '$.identity_query.variant.label') AS variant_label,
    j.judgment_id,
    jc.query_episode_id,
    json_extract(j.query_obs_ids_json, '$[0]') AS query_obs_id,
    j.candidate_entities_json,
    j.requested_model,
    j.returned_model,
    j.calibrated,
    j.choice,
    j.chosen_entity_id,
    j.probabilities_json,
    json_extract(jc.prompt_context_json, '$.identity_query.outcome') AS query_outcome,
    json_extract(jc.prompt_context_json, '$.identity_query.model_context') AS model_context,
    json_extract(jc.prompt_context_json, '$.identity_query.input_image_sha256')
        AS input_image_sha256,
    jc.episode_link_id,
    j.cost_usd,
    j.latency_ms,
    j.created_utc
FROM identity_judgments j
JOIN judgment_episode_context jc ON jc.judgment_id = j.judgment_id
WHERE json_valid(jc.prompt_context_json)
  AND json_extract(jc.prompt_context_json, '$.identity_query.variant.group_id') IS NOT NULL;
