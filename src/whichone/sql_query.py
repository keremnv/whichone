"""Strict read-only SQLite query engine (defense-in-depth authorizer + bounded limits)."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any

DEFAULT_MAX_ROWS = 100
HARD_MAX_ROWS = 500
DEFAULT_TIMEOUT_S = 5.0

_ALLOWED_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        getattr(sqlite3, "SQLITE_RECURSIVE", 33),
    }
)
_BLOCKED_FUNCTIONS = frozenset({"load_extension", "sqlite_load_extension"})


class ReadOnlyQueryError(RuntimeError):
    """Raised when a query violates read-only policy, limits, or SQLite syntax."""


def _readonly_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    dbname: str | None,
    source: str | None,
) -> int:
    if action not in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and arg2 and arg2.lower() in _BLOCKED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def open_strict_readonly(
    db_path: Path, *, timeout_s: float = DEFAULT_TIMEOUT_S
) -> sqlite3.Connection:
    """Open an existing SQLite DB in strict read-only authorizer-locked mode."""
    if not db_path.is_file():
        raise ReadOnlyQueryError(f"Database file not found: {db_path}")
    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=timeout_s)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    conn.set_authorizer(_readonly_authorizer)
    return conn


def inspect_schema(db_path: Path) -> dict[str, Any]:
    """Return read-only schema metadata (tables, views, and applied extensions)."""
    if not db_path.is_file():
        raise ReadOnlyQueryError(f"Database file not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only = ON;")
        objs = conn.execute(
            """
            SELECT type, name, sql
            FROM sqlite_master
            WHERE type IN ('table', 'view')
              AND name NOT LIKE 'sqlite_%'
            ORDER BY CASE type WHEN 'table' THEN 0 ELSE 1 END, name
            """
        ).fetchall()
        tables: dict[str, list[dict[str, Any]]] = {}
        views: dict[str, list[dict[str, Any]]] = {}
        for o in objs:
            name = str(o["name"])
            cols = [
                {
                    "name": str(c["name"]),
                    "type": str(c["type"]),
                    "notnull": bool(c["notnull"]),
                    "pk": bool(c["pk"]),
                }
                for c in conn.execute(f'PRAGMA table_info("{name}")').fetchall()
            ]
            if o["type"] == "table":
                tables[name] = cols
            else:
                views[name] = cols
        extensions: list[dict[str, Any]] = []
        if "schema_extensions" in tables:
            extensions = [
                dict(r)
                for r in conn.execute(
                    "SELECT extension_name, applied_utc, notes FROM schema_extensions "
                    "ORDER BY applied_utc"
                ).fetchall()
            ]
        runs_summary: list[dict[str, Any]] = []
        if "runs" in tables:
            runs_summary = [
                dict(r)
                for r in conn.execute(
                    "SELECT run_id, media_kind, media_name, media_width, media_height, "
                    "media_fps, model, prompt FROM runs ORDER BY run_id LIMIT 25"
                ).fetchall()
            ]
        row_counts: dict[str, int] = {}
        for tname in (
            "runs",
            "native_tracks",
            "observations",
            "appearance_episodes",
            "entities",
            "entity_episode_links",
            "identity_judgments",
            "review_events",
        ):
            if tname in tables:
                row_counts[tname] = int(
                    conn.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0]
                )
        return {
            "db_path": str(db_path),
            "runs": runs_summary,
            "row_counts": row_counts,
            "tables": tables,
            "views": views,
            "extensions": extensions,
        }
    finally:
        conn.close()


def execute_readonly_sql(
    db_path: Path,
    sql: str,
    *,
    max_rows: int = DEFAULT_MAX_ROWS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    """Execute one read-only SELECT statement and return bounded structured rows."""
    cleaned = sql.strip()
    if not cleaned:
        raise ReadOnlyQueryError("Empty SQL query.")
    if max_rows < 1 or max_rows > HARD_MAX_ROWS:
        raise ReadOnlyQueryError(
            f"max_rows must be between 1 and {HARD_MAX_ROWS} (got {max_rows})."
        )

    conn = open_strict_readonly(db_path, timeout_s=timeout_s)
    deadline = time.monotonic() + float(timeout_s)

    def _progress() -> int:
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(_progress, 10_000)
    t0 = time.perf_counter()
    try:
        cur = conn.execute(cleaned)
        if cur.description is None:
            raise ReadOnlyQueryError("Statement produced no result set (only SELECT is permitted).")
        columns = [str(col[0]) for col in cur.description]
        fetched = cur.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        rows = [dict(zip(columns, list(r), strict=True)) for r in fetched[:max_rows]]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "max_rows": max_rows,
            "elapsed_ms": elapsed_ms,
        }
    except sqlite3.OperationalError as exc:
        raise ReadOnlyQueryError(f"SQLite operational/timeout error: {exc}") from exc
    except sqlite3.DatabaseError as exc:
        raise ReadOnlyQueryError(f"SQLite read-only policy or syntax error: {exc}") from exc
    except sqlite3.ProgrammingError as exc:
        raise ReadOnlyQueryError(f"SQLite statement error: {exc}") from exc
    finally:
        conn.close()


def format_table(result: dict[str, Any]) -> str:
    """Format a bounded query result as a GitHub-style Markdown table."""
    cols = result["columns"]
    rows = result["rows"]
    if not cols:
        return "(no columns)"
    widths = [len(c) for c in cols]
    str_rows: list[list[str]] = []
    for r in rows:
        vals = ["NULL" if r[c] is None else str(r[c]) for c in cols]
        for i, v in enumerate(vals):
            if len(v) > 80:
                vals[i] = v[:77] + "..."
            widths[i] = max(widths[i], len(vals[i]))
        str_rows.append(vals)

    header = "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols)) + " |"
    sep = "| " + " | ".join("-" * widths[i] for i in range(len(cols))) + " |"
    lines = [header, sep]
    for sr in str_rows:
        lines.append("| " + " | ".join(sr[i].ljust(widths[i]) for i in range(len(cols))) + " |")
    footer = f"\n({result['row_count']} rows returned"
    if result["truncated"]:
        footer += f", TRUNCATED at max_rows={result['max_rows']}"
    footer += f", {result['elapsed_ms']} ms)"
    lines.append(footer)
    return "\n".join(lines)
