"""Read-only SQLite query tool for maintenance_records."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field, ValidationError

from config import DB_PATH

APPROVED_TABLE = "maintenance_records"
APPROVED_COLUMNS = (
    "id",
    "equipment_name",
    "issue_description",
    "category",
    "priority",
    "status",
    "reported_date",
)

FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|EXEC|EXECUTE)\b",
    re.IGNORECASE,
)


class MaintenanceQueryInput(BaseModel):
    """Validated structured filter inputs for querying maintenance records."""

    priority: Optional[str] = Field(
        default=None,
        description="Optional priority filter: High, Medium, or Low.",
    )
    status: Optional[str] = Field(
        default=None,
        description="Optional status filter: Open, In Progress, or Resolved.",
    )
    equipment_name: Optional[str] = Field(
        default=None,
        description="Optional equipment name substring filter (case-insensitive).",
    )
    category: Optional[str] = Field(
        default=None,
        description="Optional category filter (e.g., Mechanical, Electrical).",
    )
    limit: int = Field(
        default=50,
        ge=1,
        le=100,
        description="Maximum number of rows to return (1 to 100).",
    )


def _open_readonly_connection(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(
            f"Database file not found at {db_path}. Run database/seed_database.py first."
        )
    resolved = db_path.resolve()
    conn = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def validate_select_only_sql(sql: str) -> str:
    """Validate that a SQL string is a single SELECT statement on maintenance_records."""
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL query must be a non-empty string.")

    cleaned = sql.strip()
    if ";" in cleaned.rstrip(";"):
        raise ValueError("Multiple SQL statements are not permitted.")
    cleaned = cleaned.rstrip(";").strip()

    if not re.match(r"^SELECT\b", cleaned, re.IGNORECASE):
        raise ValueError("Only SELECT queries are permitted.")

    if FORBIDDEN_SQL_KEYWORDS.search(cleaned):
        raise ValueError("Write, DDL, or administrative SQL operations are not permitted.")

    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise ValueError("SQL comments are not permitted.")

    # Ensure only the approved table is referenced in FROM/JOIN
    from_matches = re.findall(r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_\.]*)", cleaned, re.IGNORECASE)
    if not from_matches or any(tbl.lower() != APPROVED_TABLE for tbl in from_matches):
        raise ValueError(f"Only the '{APPROVED_TABLE}' table may be queried.")

    return cleaned


def run_validated_select_sql(sql: str, db_path: Path = DB_PATH) -> dict[str, Any]:
    """Execute a strictly validated read-only SELECT query against maintenance_records."""
    try:
        validated_sql = validate_select_only_sql(sql)
        with _open_readonly_connection(db_path) as conn:
            cursor = conn.execute(validated_sql)
            rows = [dict(row) for row in cursor.fetchall()]
        return {
            "status": "success",
            "row_count": len(rows),
            "records": rows,
        }
    except (ValueError, FileNotFoundError, sqlite3.Error) as exc:
        return {
            "status": "error",
            "error": str(exc),
            "row_count": 0,
            "records": [],
        }


def query_maintenance_records(
    priority: Optional[str] = None,
    status: Optional[str] = None,
    equipment_name: Optional[str] = None,
    category: Optional[str] = None,
    limit: int = 50,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Query maintenance_records using parameterized, read-only SQLite filters."""
    try:
        params_model = MaintenanceQueryInput(
            priority=priority.strip() if isinstance(priority, str) and priority.strip() else None,
            status=status.strip() if isinstance(status, str) and status.strip() else None,
            equipment_name=(
                equipment_name.strip()
                if isinstance(equipment_name, str) and equipment_name.strip()
                else None
            ),
            category=category.strip() if isinstance(category, str) and category.strip() else None,
            limit=limit,
        )
    except ValidationError as exc:
        return {
            "status": "error",
            "error": f"Invalid query parameters: {exc.errors()}",
            "row_count": 0,
            "records": [],
        }

    # Guard filter strings against suspicious SQL-injection payloads while still using parameters
    for field_name, val in (
        ("priority", params_model.priority),
        ("status", params_model.status),
        ("equipment_name", params_model.equipment_name),
        ("category", params_model.category),
    ):
        if val and (";" in val or FORBIDDEN_SQL_KEYWORDS.search(val)):
            return {
                "status": "error",
                "error": f"Invalid characters or SQL keywords in filter '{field_name}'.",
                "row_count": 0,
                "records": [],
            }

    clauses: list[str] = []
    values: list[Any] = []

    if params_model.priority is not None:
        clauses.append("LOWER(priority) = LOWER(?)")
        values.append(params_model.priority)
    if params_model.status is not None:
        clauses.append("LOWER(status) = LOWER(?)")
        values.append(params_model.status)
    if params_model.equipment_name is not None:
        clauses.append("LOWER(equipment_name) LIKE LOWER(?)")
        values.append(f"%{params_model.equipment_name}%")
    if params_model.category is not None:
        clauses.append("LOWER(category) = LOWER(?)")
        values.append(params_model.category)

    columns_sql = ", ".join(APPROVED_COLUMNS)
    sql = f"SELECT {columns_sql} FROM {APPROVED_TABLE}"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id ASC LIMIT ?"
    values.append(params_model.limit)

    try:
        with _open_readonly_connection(db_path) as conn:
            cursor = conn.execute(sql, tuple(values))
            rows = [dict(row) for row in cursor.fetchall()]
        return {
            "status": "success",
            "filters": {
                "priority": params_model.priority,
                "status": params_model.status,
                "equipment_name": params_model.equipment_name,
                "category": params_model.category,
                "limit": params_model.limit,
            },
            "row_count": len(rows),
            "records": rows,
        }
    except (FileNotFoundError, sqlite3.Error) as exc:
        return {
            "status": "error",
            "error": str(exc),
            "row_count": 0,
            "records": [],
        }
