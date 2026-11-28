"""visual-entity-core: source-grounded, revisable persistent visual-entity memory."""

from __future__ import annotations

from .episodes import (
    build_trusted_episode_gallery,
    compute_episode_motion_diagnostics,
    derive_episodes_for_run,
    select_distinct_episode_obs,
)
from .identity_query import (
    CandidateEvidence,
    ContextEvidence,
    IdentityQuery,
    IdentityQueryPolicy,
    QueryVariant,
    apply_identity_query,
    pin_identity_query,
    run_identity_query,
    run_identity_query_variants,
)
from .inspect_obs import (
    InspectError,
    compare_observations,
    compare_observations_bytes,
    encode_letterbox_data_url,
    inspect_observation,
    inspect_observation_bytes,
)
from .pipeline import (
    build_identity_questions,
    classify_episode,
    decide_episode,
    ingest_from_adapter,
)
from .process import AutoLinkPolicy, RecencyRetriever, export_identities, process_runs
from .protocols import (
    CandidateRetriever,
    DecisionModelAdapter,
    DecisionResult,
    ExhaustiveSQLRetriever,
    PerceptionAdapter,
    PolicyConfig,
)
from .remote import RemotePerceptionAdapter
from .sql_query import (
    ReadOnlyQueryError,
    execute_readonly_sql,
    format_table,
    inspect_schema,
    open_strict_readonly,
)
from .store import (
    apply_extension,
    import_records,
    import_records_json,
    init_db,
    open_db,
    review_episode_link,
    seed_entity_from_episode,
)
from .tracking import ShortBufferTracker, box_iou

__all__ = [
    "AutoLinkPolicy",
    "RecencyRetriever",
    "decide_episode",
    "export_identities",
    "process_runs",
    "CandidateRetriever",
    "CandidateEvidence",
    "ContextEvidence",
    "IdentityQuery",
    "IdentityQueryPolicy",
    "DecisionModelAdapter",
    "DecisionResult",
    "ExhaustiveSQLRetriever",
    "InspectError",
    "PerceptionAdapter",
    "PolicyConfig",
    "ReadOnlyQueryError",
    "RemotePerceptionAdapter",
    "ShortBufferTracker",
    "apply_extension",
    "apply_identity_query",
    "box_iou",
    "build_identity_questions",
    "build_trusted_episode_gallery",
    "classify_episode",
    "compare_observations",
    "compare_observations_bytes",
    "compute_episode_motion_diagnostics",
    "derive_episodes_for_run",
    "encode_letterbox_data_url",
    "execute_readonly_sql",
    "format_table",
    "import_records",
    "import_records_json",
    "ingest_from_adapter",
    "init_db",
    "inspect_observation",
    "inspect_observation_bytes",
    "inspect_schema",
    "open_db",
    "open_strict_readonly",
    "review_episode_link",
    "pin_identity_query",
    "QueryVariant",
    "run_identity_query",
    "run_identity_query_variants",
    "seed_entity_from_episode",
    "select_distinct_episode_obs",
]
