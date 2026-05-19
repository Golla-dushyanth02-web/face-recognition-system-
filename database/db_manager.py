"""
database/db_manager.py — CRUD operations for the Face Recognition System.

Provides ``DatabaseManager``, a context-manager-friendly wrapper around
SQLite that exposes typed helpers for persons, attendance, and training
session records.
"""

import csv
import io
import logging
import os
import sqlite3
from datetime import datetime, timedelta
from typing import Any, Optional

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Thread-safe SQLite database manager using per-call connections.

    Each public method opens its own connection, which keeps things simple
    for a multi-threaded Flask application.  For heavier workloads, swap
    to a connection-pool approach.
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path: str = db_path or config.DATABASE_PATH

    # ── helpers ────────────────────────────────

    def _connect(self) -> sqlite3.Connection:
        """Return a new connection with row-factory enabled."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    # ── Persons ────────────────────────────────

    def add_person(
        self,
        name: str,
        employee_id: str,
        department: str = "",
        email: str = "",
        image_path: str = "",
    ) -> int:
        """Insert a new person and return their auto-generated id."""
        sql = """
            INSERT INTO persons (name, employee_id, department, email, image_path)
            VALUES (?, ?, ?, ?, ?)
        """
        conn = self._connect()
        try:
            cursor = conn.execute(sql, (name, employee_id, department, email, image_path))
            conn.commit()
            person_id: int = cursor.lastrowid  # type: ignore[assignment]
            logger.info("Added person id=%d name=%s", person_id, name)
            return person_id
        except sqlite3.IntegrityError as exc:
            logger.error("Duplicate employee_id %s: %s", employee_id, exc)
            raise ValueError(f"Employee ID '{employee_id}' already exists.") from exc
        finally:
            conn.close()

    def get_person(self, person_id: int) -> Optional[dict[str, Any]]:
        """Return a single person record or None."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM persons WHERE id = ?", (person_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_person_by_employee_id(self, employee_id: str) -> Optional[dict[str, Any]]:
        """Look up a person by their unique employee_id."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM persons WHERE employee_id = ?", (employee_id,)
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_all_persons(self, active_only: bool = True) -> list[dict[str, Any]]:
        """Return all person records, optionally filtered to active only."""
        sql = "SELECT * FROM persons"
        if active_only:
            sql += " WHERE is_active = 1"
        sql += " ORDER BY name ASC"
        conn = self._connect()
        try:
            return [dict(r) for r in conn.execute(sql).fetchall()]
        finally:
            conn.close()

    def delete_person(self, person_id: int) -> bool:
        """Soft-delete a person by setting is_active = 0."""
        conn = self._connect()
        try:
            cursor = conn.execute(
                "UPDATE persons SET is_active = 0 WHERE id = ?", (person_id,)
            )
            conn.commit()
            deleted = cursor.rowcount > 0
            if deleted:
                logger.info("Soft-deleted person id=%d", person_id)
            return deleted
        finally:
            conn.close()

    def hard_delete_person(self, person_id: int) -> bool:
        """Permanently remove a person and their attendance records."""
        conn = self._connect()
        try:
            conn.execute("DELETE FROM attendance WHERE person_id = ?", (person_id,))
            cursor = conn.execute("DELETE FROM persons WHERE id = ?", (person_id,))
            conn.commit()
            deleted = cursor.rowcount > 0
            if deleted:
                logger.info("Hard-deleted person id=%d", person_id)
            return deleted
        finally:
            conn.close()

    # ── Attendance ─────────────────────────────

    def log_attendance(
        self,
        person_id: int,
        event_type: str = "check_in",
        confidence: float = 0.0,
        session_id: str = "",
        notes: str = "",
    ) -> int:
        """Insert an attendance record and return its id."""
        sql = """
            INSERT INTO attendance (person_id, event_type, confidence, session_id, notes)
            VALUES (?, ?, ?, ?, ?)
        """
        conn = self._connect()
        try:
            cursor = conn.execute(
                sql, (person_id, event_type, confidence, session_id, notes)
            )
            conn.commit()
            record_id: int = cursor.lastrowid  # type: ignore[assignment]
            logger.info(
                "Attendance logged: person=%d type=%s conf=%.1f",
                person_id,
                event_type,
                confidence,
            )
            return record_id
        finally:
            conn.close()

    def is_within_cooldown(self, person_id: int) -> bool:
        """Return True if the person was logged within the cooldown window."""
        cutoff = datetime.utcnow() - timedelta(seconds=config.COOLDOWN_SECONDS)
        sql = """
            SELECT COUNT(*) FROM attendance
            WHERE person_id = ? AND timestamp > ?
        """
        conn = self._connect()
        try:
            count = conn.execute(sql, (person_id, cutoff.isoformat())).fetchone()[0]
            return count > 0
        finally:
            conn.close()

    def get_attendance(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        person_id: Optional[int] = None,
        department: Optional[str] = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Query attendance with optional filters.

        Args:
            date_from: ISO date string (inclusive).
            date_to:   ISO date string (inclusive, extended to end of day).
            person_id: Filter to a single person.
            department: Filter by department.
            limit:     Maximum rows returned.
        """
        sql = """
            SELECT a.*, p.name, p.employee_id, p.department
            FROM attendance a
            JOIN persons p ON a.person_id = p.id
            WHERE 1 = 1
        """
        params: list[Any] = []

        if date_from:
            sql += " AND a.timestamp >= ?"
            params.append(date_from)
        if date_to:
            sql += " AND a.timestamp <= ?"
            params.append(date_to + " 23:59:59")
        if person_id is not None:
            sql += " AND a.person_id = ?"
            params.append(person_id)
        if department:
            sql += " AND p.department = ?"
            params.append(department)

        sql += " ORDER BY a.timestamp DESC LIMIT ?"
        params.append(limit)

        conn = self._connect()
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def get_today_attendance(self) -> list[dict[str, Any]]:
        """Shortcut: attendance records for today."""
        today = datetime.utcnow().strftime("%Y-%m-%d")
        return self.get_attendance(date_from=today, date_to=today)

    def export_attendance_csv(
        self,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        department: Optional[str] = None,
    ) -> str:
        """Return attendance data as a CSV string."""
        records = self.get_attendance(
            date_from=date_from,
            date_to=date_to,
            department=department,
            limit=10000,
        )
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "ID", "Person ID", "Name", "Employee ID", "Department",
            "Event Type", "Confidence", "Timestamp", "Session ID", "Notes",
        ])
        for r in records:
            writer.writerow([
                r["id"], r["person_id"], r["name"], r["employee_id"],
                r["department"], r["event_type"], r["confidence"],
                r["timestamp"], r["session_id"], r["notes"],
            ])
        return output.getvalue()

    def get_daily_summary(self, date: Optional[str] = None) -> list[dict[str, Any]]:
        """Attendance summary grouped by department for a given date."""
        if date is None:
            date = datetime.utcnow().strftime("%Y-%m-%d")
        sql = """
            SELECT p.department,
                   COUNT(DISTINCT a.person_id) AS present_count,
                   (SELECT COUNT(*) FROM persons
                    WHERE department = p.department AND is_active = 1
                   ) AS total_count
            FROM attendance a
            JOIN persons p ON a.person_id = p.id
            WHERE a.timestamp >= ? AND a.timestamp <= ?
            GROUP BY p.department
        """
        conn = self._connect()
        try:
            rows = conn.execute(sql, (date, date + " 23:59:59")).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # ── Training Sessions ──────────────────────

    def log_training_session(
        self,
        triggered_by: str,
        persons_trained: int,
        images_used: int,
        duration_ms: int,
        status: str,
    ) -> int:
        """Record a model training run."""
        sql = """
            INSERT INTO training_sessions
                (triggered_by, persons_trained, images_used, duration_ms, status)
            VALUES (?, ?, ?, ?, ?)
        """
        conn = self._connect()
        try:
            cursor = conn.execute(
                sql, (triggered_by, persons_trained, images_used, duration_ms, status)
            )
            conn.commit()
            return cursor.lastrowid  # type: ignore[return-value]
        finally:
            conn.close()

    def get_training_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return the most recent training sessions."""
        sql = "SELECT * FROM training_sessions ORDER BY created_at DESC LIMIT ?"
        conn = self._connect()
        try:
            return [dict(r) for r in conn.execute(sql, (limit,)).fetchall()]
        finally:
            conn.close()

    # ── Stats ──────────────────────────────────

    def get_stats(self) -> dict[str, Any]:
        """Return aggregate counts for the dashboard."""
        conn = self._connect()
        try:
            total_persons = conn.execute(
                "SELECT COUNT(*) FROM persons WHERE is_active = 1"
            ).fetchone()[0]
            total_attendance = conn.execute(
                "SELECT COUNT(*) FROM attendance"
            ).fetchone()[0]
            today = datetime.utcnow().strftime("%Y-%m-%d")
            today_count = conn.execute(
                "SELECT COUNT(*) FROM attendance WHERE timestamp >= ?",
                (today,),
            ).fetchone()[0]
            return {
                "total_persons": total_persons,
                "total_attendance_records": total_attendance,
                "today_attendance": today_count,
            }
        finally:
            conn.close()
