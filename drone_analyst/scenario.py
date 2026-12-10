"""Deterministic simulation of one full day of a docked drone patrolling a property.

Frames are text descriptions (what a vision model would say about each video frame)
and telemetry is generated from the patrol route, battery model and scripted incidents.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Optional

from .models import Frame, Telemetry

DAY = date(2026, 12, 9)

ZONE_COORDS = {
    "main gate": (0.0, 0.0),
    "parking lot": (40.0, 10.0),
    "garage": (60.0, 35.0),
    "loading dock": (85.0, 40.0),
    "warehouse": (90.0, 60.0),
    "back yard": (60.0, 90.0),
    "perimeter fence": (10.0, 80.0),
    "office entrance": (30.0, 30.0),
    "dock station": (5.0, 5.0),
}

PATROL_ROUTE = ["main gate", "parking lot", "garage", "warehouse", "back yard", "perimeter fence"]

# Docked windows (HH:MM). The drone is charging and only the dock camera sees anything.
CHARGE_WINDOWS = [("06:00", "06:40"), ("14:10", "15:00"), ("21:30", "22:20")]
DRAIN_PER_MIN = 0.198


@dataclass(frozen=True)
class Item:
    """Something that is true between start and end; frames are produced on its time grid."""

    start: str
    end: str
    step: int
    text: str
    drone_at: Optional[str] = None
    status: Optional[str] = None
    altitude: Optional[float] = None


def _m(hhmm: str) -> int:
    h, mi = hhmm.split(":")
    return int(h) * 60 + int(mi)


def _dt(minute: int) -> datetime:
    return datetime(DAY.year, DAY.month, DAY.day) + timedelta(minutes=minute)


# fmt: off
EVENTS: list[Item] = [
    # Midnight loiterer at the gate (the classic example from the brief)
    Item("00:00", "00:07", 1, "Person standing near main gate, looking at the lock", drone_at="main gate"),
    Item("00:08", "00:09", 1, "Person walking away from main gate toward the road", drone_at="main gate"),

    # Fence climb
    Item("02:10", "02:11", 1, "Person climbing perimeter fence", drone_at="perimeter fence"),
    Item("02:12", "02:15", 1, "Person walking across back yard toward warehouse", drone_at="back yard"),

    # Unknown white van and after-hours warehouse activity
    Item("03:20", "03:21", 1, "White van enters through main gate", drone_at="main gate"),
    Item("03:22", "03:34", 2, "White van parked near warehouse; two people carrying boxes into warehouse", drone_at="warehouse"),
    Item("03:34", "03:44", 2, "Warehouse door open; two people loading boxes into white van", drone_at="warehouse"),
    Item("03:46", "03:47", 1, "White van exits through main gate", drone_at="main gate"),

    # Staff truck: first visit
    Item("07:55", "07:56", 1, "Blue Ford F150 enters through main gate", drone_at="main gate"),
    Item("07:57", "09:29", 15, "Blue Ford F150 parked at garage", drone_at="garage"),
    Item("09:30", "09:31", 1, "Blue Ford F150 exits through main gate", drone_at="main gate"),

    # Daytime delivery, should NOT alert
    Item("10:15", "10:19", 1, "Delivery person walking toward office entrance carrying a package", drone_at="office entrance"),

    # GPS trouble
    Item("10:20", "10:26", 2, "Video feed stable but GPS fix degraded", status="gps_degraded"),

    # Staff truck: second visit
    Item("11:55", "11:56", 1, "Blue Ford F150 enters through main gate", drone_at="main gate"),
    Item("12:00", "13:09", 15, "Blue Ford F150 parked at garage", drone_at="garage"),
    Item("13:10", "13:11", 1, "Blue Ford F150 exits through main gate", drone_at="main gate"),

    # Wind gust drops altitude
    Item("16:05", "16:09", 2, "Strong gust over parking lot, frame shaking", drone_at="parking lot", altitude=14.0),

    # Smoke near the warehouse
    Item("17:40", "17:46", 2, "Smoke rising from behind warehouse", drone_at="warehouse"),
    Item("17:48", "17:50", 2, "Smoke dissipated near warehouse; no flames visible", drone_at="warehouse"),

    # Evening visitor, daytime-style visitor should NOT alert
    Item("18:30", "18:31", 1, "Red Toyota Camry enters through main gate", drone_at="main gate"),
    Item("18:32", "19:29", 10, "Red Toyota Camry parked at parking lot", drone_at="parking lot"),
    Item("19:30", "19:31", 1, "Red Toyota Camry exits through main gate", drone_at="main gate"),

    # Late evening: unknown SUV idling at the gate
    Item("23:40", "23:48", 2, "Black SUV idling near main gate with engine running", drone_at="main gate"),
]
# fmt: on


def _charging(minute: int) -> Optional[tuple[int, int]]:
    for s, e in CHARGE_WINDOWS:
        if _m(s) <= minute <= _m(e):
            return _m(s), _m(e)
    return None


def battery_at(minute: int) -> float:
    """Piecewise battery model: drain on patrol, linear ramp to 100 while docked."""
    last_full, last_full_batt = 0, 100.0
    for s, e in CHARGE_WINDOWS:
        if minute > _m(e):
            last_full = _m(e)
    win = _charging(minute)
    if win:
        s, e = win
        start_batt = max(5.0, 100.0 - DRAIN_PER_MIN * (s - _prev_full(s)))
        frac = (minute - s) / max(1, e - s)
        return round(start_batt + (100.0 - start_batt) * frac, 1)
    return round(max(5.0, last_full_batt - DRAIN_PER_MIN * (minute - last_full)), 1)


def _prev_full(minute: int) -> int:
    prev = 0
    for s, e in CHARGE_WINDOWS:
        if _m(e) < minute:
            prev = _m(e)
    return prev


def _patrol_zone(minute: int) -> str:
    return PATROL_ROUTE[(minute // 10) % len(PATROL_ROUTE)]


def generate_day() -> list[Frame]:
    """Build every frame of the day in chronological order."""
    grids: dict[int, list[Item]] = {}
    for item in EVENTS:
        for m in range(_m(item.start), _m(item.end) + 1, item.step):
            grids.setdefault(m, [])
    baseline_times = set(range(0, 24 * 60, 10))
    times = sorted(set(grids) | baseline_times)

    frames: list[Frame] = []
    for fid, minute in enumerate(times, start=1):
        active = [it for it in EVENTS if _m(it.start) <= minute <= _m(it.end)]
        docked = _charging(minute) is not None
        if docked:
            zone, status = "dock station", "docked"
            text = "Drone docked and charging; dock camera view clear"
            altitude = 0.0
            active = []
        else:
            zone = next((it.drone_at for it in reversed(active) if it.drone_at), _patrol_zone(minute))
            status = next((it.status for it in reversed(active) if it.status), "patrol")
            altitude = next((it.altitude for it in reversed(active) if it.altitude), None)
            if altitude is None:
                altitude = round(40.0 + 2.0 * math.sin(minute / 7.0), 1)
            if active:
                text = "; ".join(it.text for it in active)
            else:
                text = f"Patrol view of {zone}; no activity"
        # Only keep minute-grid frames if some active item is on its own grid at this minute.
        on_grid = (
            minute in baseline_times
            or any((minute - _m(it.start)) % it.step == 0 for it in active)
        )
        if not on_grid:
            continue
        x, y = ZONE_COORDS[zone]
        frames.append(
            Frame(
                frame_id=len(frames) + 1,
                ts=_dt(minute),
                description=text,
                telemetry=Telemetry(zone, x, y, altitude, battery_at(minute), status),
            )
        )
    return frames
