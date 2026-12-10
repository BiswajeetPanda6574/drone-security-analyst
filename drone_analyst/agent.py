"""The agent: keeps memory across the whole day, runs rules on every frame, answers questions."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Iterable, Optional

from . import detector
from .index import FrameIndex, SYNONYMS
from .models import Alert, Detection, Frame, FrameResult, LogEntry, SEVERITY_ORDER
from .rules import ALL_RULES, Context, RuleConfig, Track

VISIT_GAP_MIN = 45        # a vehicle unseen this long and then seen again counts as a new visit
PERSON_STREAK_GAP_MIN = 4  # a stationary person unseen for this long starts a new streak


class DroneAnalystAgent:
    def __init__(self, index: Optional[FrameIndex] = None, config: Optional[RuleConfig] = None):
        self.index = index or FrameIndex()
        self.config = config or RuleConfig()
        self.tracks: dict[str, Track] = {}
        self.alerts: list[Alert] = []
        self.logs: list[LogEntry] = []
        self.results: list[FrameResult] = []
        self._last_alert: dict = {}
        self._last_logged: dict[str, tuple[str, str, datetime]] = {}

    # ------------------------------------------------------------------ ingest
    def process(self, frame: Frame) -> FrameResult:
        dets = detector.extract(frame)
        new_visit = self._update_tracks(frame, dets)
        logs = self._make_logs(frame, dets)
        ctx = Context(self.config, self.tracks, new_visit, self._last_alert)
        alerts: list[Alert] = []
        for rule in ALL_RULES:
            alerts.extend(rule(frame, dets, ctx))
        alerts.sort(key=lambda a: -SEVERITY_ORDER[a.severity])

        self.index.add(frame, dets, alerts, logs)
        self.alerts.extend(alerts)
        self.logs.extend(logs)
        result = FrameResult(frame, dets, logs, alerts)
        self.results.append(result)
        return result

    def run(self, frames: Iterable[Frame]) -> list[FrameResult]:
        return [self.process(f) for f in frames]

    # ------------------------------------------------------------------ memory
    def _update_tracks(self, frame: Frame, dets: list[Detection]) -> set[str]:
        new_visit: set[str] = set()
        seen_now = set()
        for d in dets:
            if d.kind == "hazard":
                continue
            seen_now.add(d.key)
            t = self.tracks.get(d.key)
            if t is None:
                t = Track(d.key, d.label, d.kind, d.category, frame.ts, frame.ts, d.zone)
                self.tracks[d.key] = t
                if d.kind == "vehicle":
                    new_visit.add(d.key)
            else:
                gap = (frame.ts - t.last_seen).total_seconds() / 60
                if d.kind == "vehicle" and (
                    d.activity == "entering" or gap > VISIT_GAP_MIN
                ) and d.activity != "exiting":
                    # "entering" on consecutive frames of one arrival must not double count
                    if gap > 3:
                        t.visits += 1
                        new_visit.add(d.key)
                t.last_seen, t.last_zone = frame.ts, d.zone
                t.sightings += 1
            t.zones.add(d.zone)
            if d.kind == "person":
                self._update_streak(t, d, frame.ts)
        return new_visit

    @staticmethod
    def _update_streak(t: Track, d: Detection, ts: datetime):
        if d.activity != "stationary":
            t.streak_start = None
            return
        if t.streak_start is None or (ts - t.last_seen).total_seconds() / 60 > PERSON_STREAK_GAP_MIN:
            t.streak_start = ts

    def _make_logs(self, frame: Frame, dets: list[Detection]) -> list[LogEntry]:
        out = []
        for d in dets:
            if d.kind == "hazard":
                text = f"{d.label} spotted at {d.zone}, {frame.ts:%H:%M}."
            elif d.kind == "person":
                n = f"{d.count} people" if d.count > 1 else d.label
                text = f"{n} {_verb(d.activity)} at {d.zone}, {frame.ts:%H:%M}."
            else:
                verb = "idling" if d.activity == "stationary" else _verb(d.activity)
                text = f"{d.label} {verb} at {d.zone}, {frame.ts:%H:%M}."
            sig = (d.zone, d.activity)
            last = self._last_logged.get(d.key)
            # Log on a state change, or when the object reappears after being gone a while.
            # Repeated identical frames (a truck sitting parked) are not logged again.
            changed = last is None or last[:2] != sig or frame.ts - last[2] > timedelta(minutes=30)
            if changed:
                out.append(LogEntry(frame.ts, frame.frame_id, text, d.key))
            self._last_logged[d.key] = (d.zone, d.activity, frame.ts)   # always refresh last-seen
        return out

    # ------------------------------------------------------------------ summary
    def summary(self) -> str:
        """One-paragraph description of the day built from the agent's memory and alerts."""
        if not self.results:
            return "No frames processed yet."
        stats = self.index.stats()
        vehicles = [t for t in self.tracks.values() if t.kind == "vehicle"]
        crit = [a for a in self.alerts if a.severity in ("critical", "high")]
        parts = [f"Processed {stats['frames']} frames covering "
                 f"{self.results[0].frame.ts:%H:%M}-{self.results[-1].frame.ts:%H:%M}."]
        if vehicles:
            bits = [f"{t.label} ({t.visits} visit{'s' if t.visits != 1 else ''})" for t in vehicles]
            parts.append("Vehicles: " + ", ".join(bits) + ".")
        persons = [a for a in self.alerts if a.rule in ("loitering", "intrusion", "person_after_hours")]
        if persons:
            first = persons[0]
            parts.append(f"First security concern: {first.message}")
        hazards = [a for a in self.alerts if a.rule == "hazard"]
        if hazards:
            parts.append(f"Safety: {hazards[0].message}")
        parts.append(f"{len(self.alerts)} alerts raised, {len(crit)} of them high or critical.")
        return " ".join(parts)

    # ------------------------------------------------------------------ Q&A
    def ask(self, question: str) -> str:
        """Answer a natural-language question from the index. Deterministic, no network needed."""
        q = question.lower().strip().rstrip("?")
        if not self.results:
            return "No frames have been processed yet."

        if re.search(r"\b(what|which) (objects|things)\b|\bobjects? (were|are) (in|seen)\b|\bwhat was in the video\b", q):
            objs = self.index.objects()
            return "Objects seen today:\n" + "\n".join(
                f"- {o['label']} ({o['first_seen'][11:16]}-{o['last_seen'][11:16]})" for o in objs)

        if re.search(r"\bsummar", q) or q in {"what happened", "what happened today"}:
            return self.summary()

        if re.search(r"\balerts?\b", q) and not re.search(r"\b(truck|van|car|suv|person|people)\b", q):
            sev = "high" if re.search(r"\b(critical|serious|urgent|important)\b", q) else None
            rows = self.index.alerts(min_severity=sev)
            if not rows:
                return "No alerts matched."
            return "\n".join(f"[{r['severity'].upper()}] {r['ts'][11:16]} {r['message']}" for r in rows)

        m = re.search(r"how many times.*?(?:did|was|were)?\s*(?:the\s+)?(.+?)\s*(?:enter|visit|come|arrive|appear|seen|spotted)", q)
        term = self._object_term(q)
        window = self._time_window(q)

        if term:
            rows = self.index.frames_with_object(term)
            if window:
                rows = [r for r in rows if window[0] <= datetime.fromisoformat(r["ts"]) <= window[1]]
            if not rows:
                return f"No '{term}' events found."
            if m or "how many" in q:
                return self._count_answer(term, rows)
            logs = self._logs_for(term, window)
            if logs:
                return "\n".join(logs)
            return "\n".join(f"{r['ts'][11:16]} {r['object']} {_verb(r['activity'])} at {r['object_zone']}" for r in rows)

        if window:
            rows = self.index.frames_between(*window)
            interesting = [r for r in rows if "no activity" not in r["description"] and "docked" not in r["description"]]
            if not interesting:
                return f"Nothing notable between {window[0]:%H:%M} and {window[1]:%H:%M}."
            return "\n".join(f"{r['ts'][11:16]} {r['description']}" for r in interesting)

        hits = self.index.search_text(question)
        if hits:
            return "\n".join(f"{r['ts'][11:16]} {r['description']}" for r in hits[:10])
        return "I could not match that to an object, a time range or a description. Try 'show all truck events' or 'what happened between 00:00 and 01:00'."

    # -- helpers
    def _count_answer(self, term: str, rows: list[dict]) -> str:
        key_match = [t for t in self.tracks.values() if term in t.label.lower() or term in t.key or t.category in (SYNONYMS.get(term) or [])]
        if len(key_match) == 1 and key_match[0].kind == "vehicle":
            t = key_match[0]
            return f"{t.label} entered {t.visits} time{'s' if t.visits != 1 else ''} today."
        return f"{len({r['frame_id'] for r in rows})} frames contain '{term}'."

    def _logs_for(self, term: str, window) -> list[str]:
        cats = SYNONYMS.get(term, [])
        keys = {t.key for t in self.tracks.values()
                if term in t.label.lower() or term in t.key or t.category in cats}
        out = []
        for l in self.logs:
            if l.key in keys and (not window or window[0] <= l.ts <= window[1]):
                out.append(f"{l.ts:%H:%M}  {l.text}")
        return out

    def _object_term(self, q: str) -> Optional[str]:
        for word in sorted(SYNONYMS, key=len, reverse=True):
            if re.search(rf"\b{re.escape(word)}\b", q):
                return word
        for t in self.tracks.values():
            tail = t.label.lower().split()[-1]
            if tail in q:
                return tail
        return None

    def _time_window(self, q: str):
        day = self.results[0].frame.ts.replace(hour=0, minute=0, second=0)
        m = re.search(r"between\s+(\d{1,2})(?::(\d{2}))?\s*(?:and|to|-)\s*(\d{1,2})(?::(\d{2}))?", q)
        if m:
            h1, m1, h2, m2 = int(m[1]), int(m[2] or 0), int(m[3]), int(m[4] or 0)
            return day.replace(hour=h1, minute=m1), day.replace(hour=h2 % 24, minute=m2)
        if "midnight" in q:
            return day, day.replace(hour=1, minute=0)
        if "at night" in q or "overnight" in q:
            return day, day.replace(hour=5, minute=59)
        if "morning" in q:
            return day.replace(hour=6), day.replace(hour=11, minute=59)
        if "afternoon" in q:
            return day.replace(hour=12), day.replace(hour=17, minute=59)
        if "evening" in q:
            return day.replace(hour=18), day.replace(hour=23, minute=59)
        m = re.search(r"\b(?:at|around|after)\s+(\d{1,2}):(\d{2})\b", q)
        if m:
            c = day.replace(hour=int(m[1]), minute=int(m[2]))
            return c - timedelta(minutes=15), c + timedelta(minutes=15)
        return None


def _verb(activity: str) -> str:
    return {
        "entering": "entered", "exiting": "exited", "parked": "parked", "walking": "walking",
        "stationary": "standing", "climbing": "climbing", "carrying": "carrying items",
        "running": "running", "present": "spotted",
    }.get(activity, "spotted")
