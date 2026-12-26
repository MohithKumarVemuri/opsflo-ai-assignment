"""Create and seed the SQLite maintenance_records database for Task 2."""

from __future__ import annotations

import sqlite3
from pathlib import Path
import sys

TASK_DIR = Path(__file__).resolve().parent.parent
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from config import DB_PATH

SAMPLE_RECORDS = [
    (
        1,
        "Conveyor Belt CV-01",
        "Belt tracking drift toward drive side near tail pulley",
        "Mechanical",
        "High",
        "Open",
        "2026-12-10",
    ),
    (
        2,
        "Hydraulic Press HP-02",
        "Minor hydraulic oil weep at main cylinder seal",
        "Hydraulics",
        "High",
        "In Progress",
        "2026-12-11",
    ),
    (
        3,
        "Packaging Sealer PS-04",
        "Intermittent temperature fluctuation on upper sealing jaw",
        "Electrical",
        "Medium",
        "Resolved",
        "2026-12-08",
    ),
    (
        4,
        "Exhaust Fan EF-03",
        "Elevated bearing vibration detected during routine walkdown",
        "Mechanical",
        "High",
        "Open",
        "2026-12-12",
    ),
    (
        5,
        "Air Compressor AC-01",
        "Scheduled intake air filter replacement overdue",
        "Pneumatics",
        "Low",
        "Open",
        "2026-12-09",
    ),
    (
        6,
        "CNC Milling Unit CM-05",
        "Coolant pump flow rate below baseline threshold",
        "Cooling",
        "Medium",
        "In Progress",
        "2026-12-13",
    ),
    (
        7,
        "Overhead Crane OC-02",
        "Pendant control down-button requires firm press",
        "Electrical",
        "High",
        "Open",
        "2026-12-14",
    ),
    (
        8,
        "Chiller Unit CH-01",
        "Condenser coil fins require cleaning due to dust buildup",
        "HVAC",
        "Low",
        "Resolved",
        "2026-12-05",
    ),
    (
        9,
        "Rotary Valve RV-07",
        "Unusual scraping noise during low-speed rotation",
        "Mechanical",
        "Medium",
        "Open",
        "2026-12-15",
    ),
    (
        10,
        "Boiler Feed Pump BP-02",
        "Mechanical seal inspection completed after minor drip",
        "Pumps",
        "Medium",
        "Resolved",
        "2026-12-06",
    ),
    (
        11,
        "Palletizer Robot PR-01",
        "Vacuum gripper cup wear causing occasional box slip",
        "Pneumatics",
        "High",
        "In Progress",
        "2026-12-16",
    ),
    (
        12,
        "Conveyor Belt CV-02",
        "Return roller misalignment causing edge wear",
        "Mechanical",
        "Low",
        "Open",
        "2026-12-17",
    ),
]


def seed_database(db_path: Path = DB_PATH) -> Path:
    """Create the maintenance_records table and insert sample records idempotently."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS maintenance_records (
                id INTEGER PRIMARY KEY,
                equipment_name TEXT NOT NULL,
                issue_description TEXT NOT NULL,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                status TEXT NOT NULL,
                reported_date TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO maintenance_records (
                id, equipment_name, issue_description, category, priority, status, reported_date
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            SAMPLE_RECORDS,
        )
        conn.commit()
    return db_path


if __name__ == "__main__":
    path = seed_database()
    print(f"Seeded SQLite database at: {path} ({len(SAMPLE_RECORDS)} records)")
