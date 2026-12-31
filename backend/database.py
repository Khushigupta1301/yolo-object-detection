"""SQLite database helper for persisting detection history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from backend.config import DB_PATH

VALID_DETECTION_TYPES = {"image", "video", "webcam"}


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    with closing(get_connection()) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detection_type TEXT NOT NULL,
                filename TEXT NOT NULL,
                model_mode TEXT NOT NULL,
                model_name TEXT NOT NULL,
                confidence_threshold REAL NOT NULL,
                total_objects INTEGER NOT NULL,
                class_counts_json TEXT NOT NULL,
                inference_time_ms REAL NOT NULL,
                output_url TEXT,
                thumbnail_url TEXT,
                extra_json TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _row_to_dict(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "detection_type": row["detection_type"],
        "filename": row["filename"],
        "model_mode": row["model_mode"],
        "model_name": row["model_name"],
        "confidence_threshold": row["confidence_threshold"],
        "total_objects": row["total_objects"],
        "class_counts": json.loads(row["class_counts_json"]) if row["class_counts_json"] else {},
        "inference_time_ms": row["inference_time_ms"],
        "output_url": row["output_url"],
        "thumbnail_url": row["thumbnail_url"],
        "extra": json.loads(row["extra_json"]) if row["extra_json"] else {},
        "created_at": row["created_at"],
    }


def add_record(
    detection_type: str,
    filename: str,
    model_mode: str,
    model_name: str,
    confidence_threshold: float,
    total_objects: int,
    class_counts: Dict[str, int],
    inference_time_ms: float,
    output_url: Optional[str] = None,
    thumbnail_url: Optional[str] = None,
    extra: Optional[dict] = None,
) -> dict:
    created_at = datetime.now(timezone.utc).isoformat()
    with closing(get_connection()) as conn:
        cur = conn.execute(
            """
            INSERT INTO detections (
                detection_type, filename, model_mode, model_name,
                confidence_threshold, total_objects, class_counts_json,
                inference_time_ms, output_url, thumbnail_url, extra_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                detection_type,
                filename,
                model_mode,
                model_name,
                round(float(confidence_threshold), 3),
                int(total_objects),
                json.dumps(class_counts),
                round(float(inference_time_ms), 2),
                output_url,
                thumbnail_url,
                json.dumps(extra or {}),
                created_at,
            ),
        )
        conn.commit()
        record_id = cur.lastrowid
        row = conn.execute("SELECT * FROM detections WHERE id = ?", (record_id,)).fetchone()
        return _row_to_dict(row)


def list_records(detection_type: Optional[str] = None, limit: int = 100) -> List[dict]:
    with closing(get_connection()) as conn:
        if detection_type in VALID_DETECTION_TYPES:
            rows = conn.execute(
                "SELECT * FROM detections WHERE detection_type = ? ORDER BY id DESC LIMIT ?",
                (detection_type, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM detections ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_record(record_id: int) -> Optional[dict]:
    with closing(get_connection()) as conn:
        row = conn.execute("SELECT * FROM detections WHERE id = ?", (record_id,)).fetchone()
    return _row_to_dict(row) if row else None


def delete_record(record_id: int) -> Optional[dict]:
    rec = get_record(record_id)
    if not rec:
        return None
    with closing(get_connection()) as conn:
        conn.execute("DELETE FROM detections WHERE id = ?", (record_id,))
        conn.commit()
    return rec


def clear_all_records() -> List[dict]:
    records = list_records(limit=10000)
    with closing(get_connection()) as conn:
        conn.execute("DELETE FROM detections")
        conn.commit()
    return records


def count_records() -> dict:
    with closing(get_connection()) as conn:
        total = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        images = conn.execute(
            "SELECT COUNT(*) FROM detections WHERE detection_type = 'image'"
        ).fetchone()[0]
        videos = conn.execute(
            "SELECT COUNT(*) FROM detections WHERE detection_type = 'video'"
        ).fetchone()[0]
        webcams = conn.execute(
            "SELECT COUNT(*) FROM detections WHERE detection_type = 'webcam'"
        ).fetchone()[0]
    return {"total": total, "images": images, "videos": videos, "webcams": webcams}
