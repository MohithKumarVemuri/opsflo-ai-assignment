"""Task 2 MCP Server exposing SQL, file-reading, and calculator tools over stdio."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional

# In mcp >= 2.0, FastMCP was renamed to MCPServer
from mcp.server.mcpserver import MCPServer

# Ensure task-2 root is on sys.path when launched as a subprocess
TASK_DIR = Path(__file__).resolve().parent
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from tools.calculator_tool import calculate_downtime as _calculate_downtime
from tools.file_tool import read_maintenance_file as _read_maintenance_file
from tools.sql_tool import query_maintenance_records as _query_maintenance_records

# Log to stderr only; stdout is reserved for MCP JSON-RPC stdio transport.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("task2.mcp_server")

mcp = MCPServer("opsflo-maintenance-tools")


@mcp.tool()
def query_maintenance_records(
    priority: Optional[str] = None,
    status: Optional[str] = None,
    equipment_name: Optional[str] = None,
    category: Optional[str] = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Query the read-only SQLite maintenance_records table using structured filters.

    Args:
        priority: Optional priority filter (e.g., 'High', 'Medium', 'Low').
        status: Optional status filter (e.g., 'Open', 'In Progress', 'Resolved').
        equipment_name: Optional equipment name substring filter.
        category: Optional category filter (e.g., 'Mechanical', 'Electrical').
        limit: Maximum rows to return (1 to 100, default 50).
    """
    logger.info(
        "Executing query_maintenance_records(priority=%r, status=%r, equipment_name=%r, category=%r, limit=%r)",
        priority,
        status,
        equipment_name,
        category,
        limit,
    )
    return _query_maintenance_records(
        priority=priority,
        status=status,
        equipment_name=equipment_name,
        category=category,
        limit=limit,
    )


@mcp.tool()
def read_maintenance_file(filename: str) -> dict[str, Any]:
    """Read an approved UTF-8 text file from the sample_files directory.

    Args:
        filename: Name of the file inside sample_files/ (e.g., 'maintenance.txt').
    """
    logger.info("Executing read_maintenance_file(filename=%r)", filename)
    return _read_maintenance_file(filename=filename)


@mcp.tool()
def calculate_downtime(hours: float, cost_per_hour: float) -> dict[str, Any]:
    """Calculate total equipment downtime cost as hours * cost_per_hour (INR).

    Args:
        hours: Non-negative downtime duration in hours.
        cost_per_hour: Non-negative hourly downtime cost in INR.
    """
    logger.info(
        "Executing calculate_downtime(hours=%r, cost_per_hour=%r)",
        hours,
        cost_per_hour,
    )
    return _calculate_downtime(hours=hours, cost_per_hour=cost_per_hour)


if __name__ == "__main__":
    logger.info("Starting OpsFlo Task 2 FastMCP server over stdio")
    mcp.run(transport="stdio")
