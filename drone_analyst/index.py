"""Frame-by-frame index backed by SQLite (stdlib only).

Every frame is stored with its timestamp, telemetry, text description and detections, so it
can be queried by time, by object, or by free text (FTS5 when available).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import Iterable, Optional

from .models import Alert, Detection, Frame, LogEntry

SYNONYMS = {
    "truck": ["truck"], "trucks": ["truck"], "pickup": ["truck"],
    "van": ["van"], "vans": ["van"],
    "car": ["car"], "cars": ["car"],
    "suv": ["suv"], "suvs": ["suv"],
    "vehicle": ["truck", "van", "car", "suv", "motorcycle", "bus"],
    "vehicles": ["truck", "van", "car", "suv", "motorcycle", "bus"],
    "person": ["person"], "people": ["person"], "persons": ["person"],
    "smoke": ["smoke"], "fire": ["fire"],
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames(
  frame_id INTEGER PRIMARY KEY, ts TEXT NOT NULL, description TEXT NOT NULL,
  location TEXT, x REAL, y REAL, altitude_m REAL, battery_pct REAL, status TEXT);
CREATE INDEX IF NOT EXISTS idx_frames_ts ON frames(ts);
CREATE TABLE IF NOT EXISTS detections(
  id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER NOT NULL, ts TEXT NOT NULL,
  kind TEXT, category TEXT, label TEXT, key TEXT, zone TEXT, activity TEXT, count INTEGER);
CREATE INDEX IF NOT EXISTS idx_det_cat ON detections(category);
CREATE INDEX IF NOT EXISTS idx_det_key ON detections(key);
CREATE INDEX IF NOT EXISTS idx_det_ts ON detections(ts);
CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER, ts TEXT NOT NULL, severity TEXT,
  rule TEXT, kind TEXT, message TEXT, recommendation TEXT, zone TEXT);
CREATE TABLE IF NOT EXISTS logs(
  id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER, ts TEXT NOT NULL, key TEXT, text TEXT);
"""


def _iso(ts: datetime | str) -> str:
    return ts if isinstance(ts, str) else ts.isoformat(timespec="seconds")


class FrameIndex:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        try:
            self.db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(description)")
            self.fts = True
        except sqlite3.OperationalError:
            self.fts = False

    # ---------- writes ----------
    def add(self, frame: Frame, dets: Iterable[Detection], alerts: Iterable[Alert], logs: Iterable[LogEntry]):
        t, ts = frame.telemetry, _iso(frame.ts)
        self.db.execute(
            "INSERT OR REPLACE INTO frames VALUES (?,?,?,?,?,?,?,?,?)",
            (frame.frame_id, ts, frame.description, t.location, t.x, t.y, t.altitude_m, t.battery_pct, t.status))
        if self.fts:
            self.db.execute("INSERT INTO frames_fts(rowid, description) VALUES (?,?)", (frame.frame_id, frame.description))
        self.db.executemany(
            "INSERT INTO detections(frame_id,ts,kind,category,label,key,zone,activity,count) VALUES (?,?,?,?,?,?,?,?,?)",
            [(frame.frame_id, ts, d.kind, d.category, d.label, d.key, d.zone, d.activity, d.count) for d in dets])
        self.db.executemany(
            "INSERT INTO alerts(frame_id,ts,severity,rule,kind,message,recommendation,zone) VALUES (?,?,?,?,?,?,?,?)",
            [(a.frame_id, _iso(a.ts), a.severity, a.rule, a.kind, a.message, a.recommendation, a.zone) for a in alerts])
        self.db.executemany(
            "INSERT INTO logs(frame_id,ts,key,text) VALUES (?,?,?,?)",
            [(l.frame_id, _iso(l.ts), l.key, l.text) for l in logs])
        self.db.commit()

    # ---------- queries ----------
    def _rows(self, sql: str, args: tuple = ()) -> list[dict]:
        return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def frames_between(self, start: datetime | str, end: datetime | str, zone: Optional[str] = None) -> list[dict]:
        sql, args = "SELECT * FROM frames WHERE ts >= ? AND ts <= ?", [_iso(start), _iso(end)]
        if zone:
            sql += " AND location = ?"; args.append(zone)
        return self._rows(sql + " ORDER BY ts", tuple(args))

    def frames_with_object(self, term: str) -> list[dict]:
        """All frames that contain an object. `term` may be a category ('truck') or part of a label ('f150')."""
        term = term.lower().strip()
        cats = SYNONYMS.get(term)
        if cats:
            where, args = f"d.category IN ({','.join('?' * len(cats))})", tuple(cats)
        else:
            where, args = "(lower(d.label) LIKE ? OR lower(d.key) LIKE ?)", (f"%{term}%", f"%{term}%")
        return self._rows(
            f"""SELECT DISTINCT f.*, d.label AS object, d.activity, d.zone AS object_zone
                FROM detections d JOIN frames f ON f.frame_id = d.frame_id
                WHERE {where} ORDER BY f.ts""", args)

    def search_text(self, query: str, limit: int = 50) -> list[dict]:
        if self.fts:
            q = " ".join(w for w in query.replace('"', " ").split() if w)
            try:
                return self._rows(
                    "SELECT f.* FROM frames_fts JOIN frames f ON f.frame_id = frames_fts.rowid "
                    "WHERE frames_fts MATCH ? ORDER BY f.ts LIMIT ?", (q, limit))
            except sqlite3.OperationalError:
                pass
        return self._rows("SELECT * FROM frames WHERE lower(description) LIKE ? ORDER BY ts LIMIT ?",
                          (f"%{query.lower()}%", limit))

    def alerts(self, min_severity: Optional[str] = None, kind: Optional[str] = None) -> list[dict]:
        order = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}
        rows = self._rows("SELECT * FROM alerts ORDER BY ts, id")
        if min_severity:
            rows = [r for r in rows if order[r["severity"]] >= order[min_severity]]
        if kind:
            rows = [r for r in rows if r["kind"] == kind]
        return rows

    def logs(self, key: Optional[str] = None) -> list[dict]:
        if key:
            return self._rows("SELECT * FROM logs WHERE key = ? ORDER BY ts, id", (key,))
        return self._rows("SELECT * FROM logs ORDER BY ts, id")

    def objects(self) -> list[dict]:
        """One row per distinct object with first/last seen and frame count."""
        return self._rows(
            """SELECT label, kind, category, key, COUNT(DISTINCT frame_id) AS frames,
                      MIN(ts) AS first_seen, MAX(ts) AS last_seen
               FROM detections GROUP BY label, kind, category, key ORDER BY first_seen""")

    def hourly_counts(self) -> list[dict]:
        return self._rows(
            """SELECT substr(ts, 12, 2) AS hour, COUNT(DISTINCT frame_id) AS frames,
                      (SELECT COUNT(*) FROM alerts a WHERE substr(a.ts,12,2) = substr(f.ts,12,2)) AS alerts
               FROM frames f GROUP BY hour ORDER BY hour""")

    def stats(self) -> dict:
        one = lambda sql: self.db.execute(sql).fetchone()[0]
        return {
            "frames": one("SELECT COUNT(*) FROM frames"),
            "detections": one("SELECT COUNT(*) FROM detections"),
            "alerts": one("SELECT COUNT(*) FROM alerts"),
            "logs": one("SELECT COUNT(*) FROM logs"),
        }
