"""
Incident Database Manager for AI Smart Surveillance.
Uses SQLite for ACID persistence across application restarts.
"""

import os
import json
import sqlite3
import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "alerts" / "incidents.db"
JSON_LOG_PATH = PROJECT_ROOT / "alerts" / "incidents.json"
CSV_LOG_PATH = PROJECT_ROOT / "alerts" / "incidents.csv"
SNAPSHOTS_DIR = PROJECT_ROOT / "alerts" / "snapshots"


def get_db_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            incident_id TEXT UNIQUE NOT NULL,
            timestamp TEXT NOT NULL,
            threat_type TEXT NOT NULL,
            confidence REAL NOT NULL,
            camera_source TEXT DEFAULT 'Camera-01',
            details TEXT,
            snapshot_path TEXT,
            acknowledged INTEGER DEFAULT 0,
            acknowledged_at TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()

    # Seed existing incidents from JSON file if table is empty
    cursor.execute("SELECT COUNT(*) FROM incidents")
    count = cursor.fetchone()[0]
    if count == 0 and JSON_LOG_PATH.exists():
        try:
            with open(JSON_LOG_PATH, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    inc_id = item.get("incident_id")
                    ts = item.get("timestamp", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                    ttype = item.get("threat_type", "UNKNOWN_THREAT")
                    conf = float(item.get("confidence", 0.0))
                    det = json.dumps(item.get("details", {}))
                    snap = item.get("snapshot_path", "")
                    cam = item.get("camera_source", "Camera-01")

                    cursor.execute("""
                        INSERT OR IGNORE INTO incidents (incident_id, timestamp, threat_type, confidence, camera_source, details, snapshot_path, acknowledged)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                    """, (inc_id, ts, ttype, conf, cam, det, snap))
            conn.commit()
        except Exception as e:
            print(f"[DB] Error seeding incidents from JSON: {e}")

    conn.close()


def insert_incident(
    incident_id: str,
    threat_type: str,
    confidence: float,
    camera_source: str = "Camera-01",
    details: Optional[Dict[str, Any]] = None,
    snapshot_path: str = ""
) -> Dict[str, Any]:
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    det_str = json.dumps(details or {})

    cursor.execute("""
        INSERT INTO incidents (incident_id, timestamp, threat_type, confidence, camera_source, details, snapshot_path, acknowledged)
        VALUES (?, ?, ?, ?, ?, ?, ?, 0)
    """, (incident_id, now_str, threat_type, float(confidence), camera_source, det_str, snapshot_path))
    conn.commit()
    conn.close()

    return {
        "incident_id": incident_id,
        "timestamp": now_str,
        "threat_type": threat_type,
        "confidence": confidence,
        "camera_source": camera_source,
        "details": details or {},
        "snapshot_path": snapshot_path,
        "acknowledged": 0
    }


def get_all_incidents(
    search_query: str = "",
    threat_filter: str = "ALL",
    date_filter: Optional[str] = None,
    limit: int = 100
) -> List[Dict[str, Any]]:
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()

    query = "SELECT * FROM incidents WHERE 1=1"
    params = []

    if threat_filter and threat_filter != "ALL":
        query += " AND threat_type = ?"
        params.append(threat_filter)

    if search_query:
        query += " AND (incident_id LIKE ? OR threat_type LIKE ? OR camera_source LIKE ? OR details LIKE ?)"
        wildcard = f"%{search_query}%"
        params.extend([wildcard, wildcard, wildcard, wildcard])

    if date_filter:
        query += " AND timestamp LIKE ?"
        params.append(f"{date_filter}%")

    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)

    cursor.execute(query, params)
    rows = cursor.fetchall()
    results = []
    for r in rows:
        results.append({
            "id": r["id"],
            "incident_id": r["incident_id"],
            "timestamp": r["timestamp"],
            "threat_type": r["threat_type"],
            "confidence": r["confidence"],
            "camera_source": r["camera_source"],
            "details": json.loads(r["details"]) if r["details"] else {},
            "snapshot_path": r["snapshot_path"],
            "acknowledged": bool(r["acknowledged"]),
            "acknowledged_at": r["acknowledged_at"]
        })

    conn.close()
    return results


def acknowledge_incident(incident_id: str) -> bool:
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        UPDATE incidents
        SET acknowledged = 1, acknowledged_at = ?
        WHERE incident_id = ?
    """, (now_str, incident_id))
    rows_affected = cursor.rowcount
    conn.commit()
    conn.close()
    return rows_affected > 0


def get_incident_counts() -> Dict[str, int]:
    init_db()
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM incidents")
    total = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM incidents WHERE acknowledged = 0")
    unacknowledged = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM incidents WHERE threat_type LIKE '%WEAPON%'")
    weapons = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM incidents WHERE threat_type LIKE '%VIOLENCE%'")
    violence = cursor.fetchone()[0]

    conn.close()
    return {
        "total": total,
        "active_alerts": unacknowledged,
        "weapon_incidents": weapons,
        "violence_incidents": violence
    }

