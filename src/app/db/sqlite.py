import json
import sqlite3
from datetime import datetime
from pathlib import Path

from app.core.schemas import PredictionRecord


class PredictionRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    model_key TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    image_name TEXT NOT NULL,
                    predicted_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    raw_result TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_prediction(self, record: PredictionRecord) -> PredictionRecord:
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO predictions (
                    timestamp,
                    model_key,
                    task_type,
                    image_name,
                    predicted_class,
                    confidence,
                    raw_result
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.timestamp.isoformat(),
                    record.model_key,
                    record.task_type,
                    record.image_name,
                    record.predicted_class,
                    record.confidence,
                    json.dumps(record.raw_result, ensure_ascii=True),
                ),
            )
            conn.commit()
            saved_id = int(cursor.lastrowid)

        record.id = saved_id
        return record

    def fetch_recent(self, limit: int = 20) -> list[PredictionRecord]:
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, timestamp, model_key, task_type, image_name, predicted_class, confidence, raw_result
                FROM predictions
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cursor.fetchall()

        results: list[PredictionRecord] = []
        for row in rows:
            results.append(
                PredictionRecord(
                    id=row[0],
                    timestamp=datetime.fromisoformat(row[1]),
                    model_key=row[2],
                    task_type=row[3],
                    image_name=row[4],
                    predicted_class=row[5],
                    confidence=float(row[6]),
                    raw_result=json.loads(row[7]),
                )
            )
        return results
