"""Alert rules. Every rule is a small function so it is easy to read, test and tune.

Rules see the current frame, its detections and the agent's memory (tracks), so they can
reason across time (dwell, repeat visits) and not only about one frame in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable

from .models import Alert, Detection, Frame


@dataclass
class RuleConfig:
    night_start_hour: int = 22
    night_end_hour: int = 6
    night_dwell_min: int = 1          # stationary person at night -> loitering after this many minutes
    day_dwell_min: int = 15           # same during the day
    battery_low: float = 20.0
    battery_critical: float = 10.0
    min_altitude_m: float = 20.0
    max_altitude_m: float = 120.0
    cooldown_min: int = 30            # do not repeat the same alert inside this window
    known_vehicles: tuple[str, ...] = ("blue ford f150",)

    def is_night(self, ts: datetime) -> bool:
        return ts.hour >= self.night_start_hour or ts.hour < self.night_end_hour


@dataclass
class Track:
    """What the agent remembers about one object (a vehicle, or a person in one zone)."""

    key: str
    label: str
    kind: str
    category: str
    first_seen: datetime
    last_seen: datetime
    last_zone: str
    visits: int = 1
    sightings: int = 1
    zones: set[str] = field(default_factory=set)
    streak_start: datetime | None = None   # start of the current stationary streak


@dataclass
class Context:
    config: RuleConfig
    tracks: dict[str, Track]
    new_visit: set[str]                 # keys whose visit count increased on this frame
    last_alert: dict[tuple[str, str], datetime]


Rule = Callable[[Frame, list[Detection], Context], list[Alert]]


def _cooldown_ok(ctx: Context, rule: str, key: str, ts: datetime) -> bool:
    last = ctx.last_alert.get((rule, key))
    if last is not None and ts - last < timedelta(minutes=ctx.config.cooldown_min):
        return False
    ctx.last_alert[(rule, key)] = ts
    return True


def _hhmm(ts: datetime) -> str:
    return ts.strftime("%H:%M")


def person_after_hours(frame, dets, ctx):
    if not ctx.config.is_night(frame.ts):
        return []
    out = []
    for d in dets:
        if d.kind == "person" and _cooldown_ok(ctx, "person_after_hours", d.zone, frame.ts):
            out.append(Alert(
                frame.ts, "medium", "person_after_hours", "security",
                f"Person detected at {d.zone} after hours, {_hhmm(frame.ts)}.",
                "Check whether anyone is scheduled on site; keep the drone on this zone.",
                frame.frame_id, d.zone))
    return out


def loitering(frame, dets, ctx):
    out = []
    night = ctx.config.is_night(frame.ts)
    threshold = ctx.config.night_dwell_min if night else ctx.config.day_dwell_min
    for d in dets:
        if d.kind != "person" or d.activity != "stationary":
            continue
        track = ctx.tracks.get(d.key)
        if not track or track.streak_start is None:
            continue
        dwell = (frame.ts - track.streak_start).total_seconds() / 60
        if dwell >= threshold and _cooldown_ok(ctx, "loitering", d.zone, frame.ts):
            sev = "high" if night else "low"
            out.append(Alert(
                frame.ts, sev, "loitering", "security",
                f"Person loitering at {d.zone}, {_hhmm(frame.ts)}.",
                "Review live feed and dispatch a guard if the person stays." if night
                else "Monitor; no action unless the person stays much longer.",
                frame.frame_id, d.zone))
    return out


def intrusion(frame, dets, ctx):
    out = []
    for d in dets:
        climbing = d.kind == "person" and d.activity == "climbing"
        forced = d.category == "forced_entry"
        if (climbing or forced) and _cooldown_ok(ctx, "intrusion", d.zone, frame.ts):
            out.append(Alert(
                frame.ts, "critical", "intrusion", "security",
                f"Possible intrusion at {d.zone}, {_hhmm(frame.ts)}.",
                "Dispatch security immediately and notify the owner; keep the drone tracking the person.",
                frame.frame_id, d.zone))
    return out


def unknown_vehicle_after_hours(frame, dets, ctx):
    if not ctx.config.is_night(frame.ts):
        return []
    out = []
    for d in dets:
        if d.kind == "vehicle" and d.key not in ctx.config.known_vehicles \
                and _cooldown_ok(ctx, "unknown_vehicle", d.key, frame.ts):
            out.append(Alert(
                frame.ts, "high", "unknown_vehicle_after_hours", "security",
                f"Unrecognised vehicle ({d.label}) at {d.zone} after hours, {_hhmm(frame.ts)}.",
                "Verify with the owner; record plate details on the next pass.",
                frame.frame_id, d.zone))
    return out


def suspected_theft(frame, dets, ctx):
    """Cross-signal rule: after hours, people handling items next to a vehicle we do not know."""
    if not ctx.config.is_night(frame.ts):
        return []
    people = [d for d in dets if d.kind == "person" and d.activity == "carrying"]
    out = []
    for p in people:
        vehicle = next((v for v in dets if v.kind == "vehicle" and v.zone == p.zone
                        and v.key not in ctx.config.known_vehicles), None)
        if vehicle and _cooldown_ok(ctx, "suspected_theft", p.zone, frame.ts):
            out.append(Alert(
                frame.ts, "critical", "suspected_theft", "security",
                f"Possible theft at {p.zone}: people moving items near unrecognised {vehicle.label}, {_hhmm(frame.ts)}.",
                "Alert security and the owner now; keep the drone recording the vehicle and the people.",
                frame.frame_id, p.zone))
    return out


def suspicious_item(frame, dets, ctx):
    out = []
    for d in dets:
        if d.category == "suspicious_item" and _cooldown_ok(ctx, "suspicious_item", d.zone, frame.ts):
            night = ctx.config.is_night(frame.ts)
            out.append(Alert(
                frame.ts, "critical" if night else "high", "suspicious_item", "security",
                f"Person with a {d.label.lower()} at {d.zone}, {_hhmm(frame.ts)}.",
                "Treat as a possible break-in: dispatch security now and keep the drone on the subject.",
                frame.frame_id, d.zone))
    return out


def analysis_gap(frame, dets, ctx):
    """Be honest about blind spots: say so when the vision model could not read a frame."""
    if not frame.description.startswith("[unanalysed]"):
        return []
    if not _cooldown_ok(ctx, "analysis_gap", "vision", frame.ts):
        return []
    return [Alert(
        frame.ts, "low", "analysis_gap", "safety",
        f"Frame at {_hhmm(frame.ts)} was not analysed: {frame.description.removeprefix('[unanalysed]').strip()}",
        "Coverage has a gap here. Re-run analysis or review this footage manually.",
        frame.frame_id, frame.telemetry.location)]


def hazard(frame, dets, ctx):
    out = []
    for d in dets:
        if d.category in ("smoke", "fire") and _cooldown_ok(ctx, "hazard", d.key, frame.ts):
            out.append(Alert(
                frame.ts, "critical", "hazard", "safety",
                f"{d.label} detected at {d.zone}, {_hhmm(frame.ts)}.",
                "Call the fire service and notify site staff; keep the drone at a safe distance.",
                frame.frame_id, d.zone))
        elif d.category == "open_door" and ctx.config.is_night(frame.ts) \
                and _cooldown_ok(ctx, "open_door", d.key, frame.ts):
            out.append(Alert(
                frame.ts, "high", "open_door_after_hours", "security",
                f"Door open at {d.zone} after hours, {_hhmm(frame.ts)}.",
                "Confirm the access is authorised; lock the door remotely if possible.",
                frame.frame_id, d.zone))
    return out


def repeat_visits(frame, dets, ctx):
    out = []
    for key in ctx.new_visit:
        t = ctx.tracks[key]
        if t.kind != "vehicle" or t.visits < 2:
            continue
        known = key in ctx.config.known_vehicles
        out.append(Alert(
            frame.ts, "info" if known else "medium", "repeat_visits", "insight",
            f"{t.label} has entered {t.visits} times today.",
            "Expected for staff vehicles." if known else "Unknown vehicle returning; consider adding it to the watch list.",
            frame.frame_id, t.last_zone))
    return out


def drone_health(frame, dets, ctx):
    t, cfg, out = frame.telemetry, ctx.config, []
    if t.status == "docked":
        return out
    if t.battery_pct < cfg.battery_critical and _cooldown_ok(ctx, "battery_critical", "drone", frame.ts):
        out.append(Alert(frame.ts, "high", "battery_critical", "safety",
                         f"Drone battery critical at {t.battery_pct:.0f}%, {_hhmm(frame.ts)}.",
                         "Return to dock now.", frame.frame_id, t.location))
    elif t.battery_pct < cfg.battery_low and _cooldown_ok(ctx, "battery_low", "drone", frame.ts):
        out.append(Alert(frame.ts, "medium", "battery_low", "safety",
                         f"Drone battery low at {t.battery_pct:.0f}%, {_hhmm(frame.ts)}.",
                         "Schedule a return to dock; coverage will pause while it charges.",
                         frame.frame_id, t.location))
    if not cfg.min_altitude_m <= t.altitude_m <= cfg.max_altitude_m \
            and _cooldown_ok(ctx, "altitude", "drone", frame.ts):
        out.append(Alert(frame.ts, "medium", "altitude_out_of_range", "safety",
                         f"Drone altitude {t.altitude_m:.0f} m is outside the safe range, {_hhmm(frame.ts)}.",
                         "Climb to patrol altitude and check wind conditions.",
                         frame.frame_id, t.location))
    if t.status == "gps_degraded" and _cooldown_ok(ctx, "gps", "drone", frame.ts):
        out.append(Alert(frame.ts, "high", "gps_degraded", "safety",
                         f"GPS fix degraded, {_hhmm(frame.ts)}.",
                         "Hold position or return to dock using visual navigation.",
                         frame.frame_id, t.location))
    return out


ALL_RULES: list[Rule] = [
    person_after_hours, loitering, intrusion, unknown_vehicle_after_hours,
    suspected_theft, suspicious_item, analysis_gap, hazard, repeat_visits, drone_health,
]
