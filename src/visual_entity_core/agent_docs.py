"""Bundled concise schema reference and epistemic operating instructions for agents."""

from __future__ import annotations

AGENT_INSTRUCTIONS = """# Operating Rules for Visual-Entity Memory Agents

1. ALWAYS call `get_schema` first. It returns exact table/view schemas, `row_counts`, and the
   exact `runs` inventory (`run_id` is ALWAYS an integer like `1`, never a filename string, and
   `media_name` may include suffixes like `_2fps.mp4`). Never filter `runs` by a guessed string.
2. Check `row_counts` from `get_schema`: if `entities == 0` (Layer 1 + 1.5 run without identity
   linking), query `v_episode_summary`, `observations`, `v_episode_concurrent_overlaps`, and
   `v_episode_spatial_contacts` directly instead of `v_entity_trusted_timeline`.
3. Never equate `native_tracks.native_track_id` with physical object identity. A single native
   tracker track can merge different physical objects across disappearance gaps; use
   `appearance_episodes` and `entity_episode_links` (or `v_entity_trusted_timeline`).
4. Strictly separate trusted (`status = 'accepted'`) from provisional (`status = 'proposed'`)
   and `rejected` / `superseded` links. Note that `entity_episode_links.status` holds the
   CURRENT link status (e.g. `'rejected'`), while `review_events` stores transition history
   (`old_status -> new_status`).
5. Distinguish absence of observations from physical absence. Unobserved gaps only prove no
   detection was recorded, not that an object ceased to exist.
6. Check `v_episode_judgments_audit` (single-query join over `identity_judgments`,
   `judgment_episode_context`, `entity_episode_links`, and `review_events`) to audit rejected
   proposals, competing or uncertain judgments (`policy_outcome = 'uncertain_unlinked'`,
   `calibrated = 0`, `probabilities_json`, `choice_confidence`, `any_match_noul`).
7. Treat `observations.class_name` from prompt-free detectors as a noisy Layer 1 hint rather
   than ground truth; verify with visual inspection when class names look unusual or conflicting.
8. Whenever a question asks for ANY visual attribute (colors, text/book titles, clothing,
   actions/posture, verifying whether a detection is a false positive, or distinguishing unlinked
   episodes), FIRST narrow candidate episodes/entities via SQL, THEN ALWAYS call
   `inspect_observation` (`view='strip'` across an episode or `view='frame'` for full scene
   context) or `compare_observations` (across distinct entities/episodes). If a single `crop` is
   blurry, inspect a multi-frame `strip` or `frame` before concluding.
9. Preserve uncertainty and cite exact provenance IDs (`run_id`, `obs_id`, `episode_id`,
   `episode_link_id`, `judgment_id`, frame/timestamp ranges).
"""

SCHEMA_SUMMARY = """# visual-entity-core v1 Schema Summary

- Layer 1 (Observed, immutable):
  - runs(run_id, source_json_path, media_kind, media_name, media_path, media_width,
         media_height, media_fps, model, prompt, outcome, timestamp_utc)
  - native_tracks(track_pk, run_id, native_track_id)
  - observations(obs_id, run_id, track_pk, obs_index, frame_index, timestamp_s, class_name,
                 bbox_x1, bbox_y1, bbox_x2, bbox_y2, confidence, keyframe_path, crop_path,
                 mask_json_ref)
- Layer 1.5 (Derived, deterministic):
  - appearance_episodes(episode_id, run_id, track_pk, episode_index, start_frame, end_frame,
                        start_timestamp_s, end_timestamp_s, obs_count, derivation_method,
                        derivation_params_json)
  - episode_observations(episode_id, obs_id)
  - Views: v_episode_summary, v_native_track_episodes, v_entity_trusted_timeline,
           v_episode_gaps, v_episode_concurrent_overlaps, v_episode_spatial_contacts,
           v_episode_judgments_audit, v_identity_query_variants
- Layer 2 (Revisable hypotheses & judgments):
  - entities(entity_id, label, notes, created_utc)
  - entity_episode_links(episode_link_id, entity_id, episode_id, status, confidence, source,
                         reason, created_utc)
  - identity_judgments(judgment_id, query_track_pk, query_obs_ids_json, candidate_entities_json,
                       request_format, requested_model, returned_model, choice,
                       chosen_entity_id, probabilities_json, choice_confidence, any_match_noul,
                       calibrated, policy_outcome, latency_ms, input_tokens, output_tokens,
                       cost_usd)
  - judgment_episode_context(judgment_id, query_episode_id, episode_link_id,
                             candidate_episodes_json, questions_json, prompt_context_json)
  - review_events(review_id, episode_link_id, old_status, new_status, reviewer, reason,
                  created_utc)
"""
