"""Bundled concise schema reference and epistemic operating instructions for agents."""

from __future__ import annotations

AGENT_INSTRUCTIONS = """# Operating Rules for Visual-Entity Memory Agents

1. Inspect the schema first (`schema` / `get_schema`). Never guess table or column names.
2. Never equate `native_tracks.native_track_id` with physical object identity. A single native
   tracker track can merge different physical objects across disappearance gaps; always use
   `appearance_episodes` and `entity_episode_links`.
3. Strictly separate trusted (`status = 'accepted'`) from provisional (`status = 'proposed'`)
   and rejected/superseded links. Use `v_entity_trusted_timeline` for trusted entity timelines
   and query `entity_episode_links` explicitly to audit unreviewed proposals.
4. Distinguish absence of observations from physical absence. Unobserved gaps only prove no
   detection was recorded, not that an object ceased to exist.
5. Check `identity_judgments` + `judgment_episode_context` for competing or uncertain judgments
   (`policy_outcome = 'uncertain_unlinked'`, `calibrated = 0`, `probabilities_json`,
   `choice_confidence`, `any_match_noul`).
6. Treat `observations.class_name` from prompt-free detectors as a noisy Layer 1 hint rather
   than ground truth; verify with visual inspection when class names look unusual or conflicting.
7. Use Layer 1.5 views (`v_episode_summary`, `v_native_track_episodes`, `v_episode_gaps`,
   `v_episode_concurrent_overlaps`, `v_episode_spatial_contacts`) to filter temporal and spatial
   candidate windows before looking at pixels.
8. Inspect raw pixels selectively via `inspect_obs` (`crop`, `frame`, `strip`) or `compare_obs`
   when SQL flags ambiguity, `obs_count = 1` glitches, visual attributes/text, or candidate
   interactions.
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
           v_episode_gaps, v_episode_concurrent_overlaps, v_episode_spatial_contacts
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
