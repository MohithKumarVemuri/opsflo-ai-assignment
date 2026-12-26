"""Unit tests for Task 2 tools (SQLite, restricted file reader, calculator)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

TASK_DIR = Path(__file__).resolve().parent.parent
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from database.seed_database import SAMPLE_RECORDS, seed_database
from tools.calculator_tool import calculate_downtime
from tools.file_tool import read_maintenance_file
from tools.sql_tool import query_maintenance_records, run_validated_select_sql


@pytest.fixture()
def seeded_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_maintenance.db"
    return seed_database(db_file)


def test_calculate_downtime_valid():
    result = calculate_downtime(hours=5, cost_per_hour=2000)
    assert result["status"] == "success"
    assert result["total_cost"] == 10000.0
    assert result["currency"] == "INR"
    assert result["formatted_total"] == "₹10,000.00"


@pytest.mark.parametrize(
    "hours,rate",
    [
        (-1, 2000),
        (5, -200),
        (float("nan"), 100),
        (float("inf"), 100),
        ("five", 100),
        (True, 100),
        (None, 100),
    ],
)
def test_calculate_downtime_invalid_inputs(hours, rate):
    result = calculate_downtime(hours=hours, cost_per_hour=rate)
    assert result["status"] == "error"
    assert result["total_cost"] is None


def test_query_all_maintenance_records(seeded_db: Path):
    result = query_maintenance_records(db_path=seeded_db)
    assert result["status"] == "success"
    assert result["row_count"] == len(SAMPLE_RECORDS)
    assert len(result["records"]) == len(SAMPLE_RECORDS)


def test_query_high_priority_records(seeded_db: Path):
    result = query_maintenance_records(priority="High", db_path=seeded_db)
    assert result["status"] == "success"
    assert result["row_count"] > 0
    assert all(row["priority"] == "High" for row in result["records"])


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE maintenance_records",
        "DELETE FROM maintenance_records WHERE id = 1",
        "INSERT INTO maintenance_records VALUES (99, 'x', 'x', 'x', 'High', 'Open', '2026-01-01')",
        "UPDATE maintenance_records SET status = 'Closed'",
        "SELECT * FROM maintenance_records; DROP TABLE maintenance_records;",
        "SELECT * FROM sqlite_master",
        "PRAGMA table_info(maintenance_records)",
    ],
)
def test_destructive_sql_rejected(seeded_db: Path, bad_sql: str):
    result = run_validated_select_sql(bad_sql, db_path=seeded_db)
    assert result["status"] == "error"
    assert result["row_count"] == 0


def test_sql_filter_rejects_injection_payload(seeded_db: Path):
    result = query_maintenance_records(
        priority="High; DROP TABLE maintenance_records",
        db_path=seeded_db,
    )
    assert result["status"] == "error"


def test_read_approved_maintenance_file():
    result = read_maintenance_file("maintenance.txt")
    assert result["status"] == "success"
    assert result["filename"] == "maintenance.txt"
    assert "Conveyor Belt" in result["content"]


@pytest.mark.parametrize(
    "bad_filename",
    [
        "../config.py",
        "..\\server.py",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "subdir/maintenance.txt",
        "",
        "   ",
        "does_not_exist.txt",
    ],
)
def test_read_file_rejects_traversal_and_missing(bad_filename: str):
    result = read_maintenance_file(bad_filename)
    assert result["status"] == "error"
    assert result["content"] is None


def test_read_file_rejects_symlink_escape(tmp_path: Path):
    approved = tmp_path / "sample_files"
    approved.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP SECRET", encoding="utf-8")

    link_path = approved / "escape.txt"
    try:
        os.symlink(outside, link_path)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation requires elevated privileges on this Windows host.")

    result = read_maintenance_file("escape.txt", base_dir=approved)
    assert result["status"] == "error"
    assert "escapes" in result["error"].lower()
