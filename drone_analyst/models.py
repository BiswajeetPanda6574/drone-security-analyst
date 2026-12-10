"""Plain data classes shared by every stage of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

SEVERITY_ORDER = {"info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


@dataclass(frozen=True)
class Telemetry:
    location: str            # nearest named zone, e.g. "main gate"
    x: float                 # metres east of the dock
    y: float                 # metres north of the dock
    altitude_m: float
    battery_pct: float
    status: str              # patrol | docked | gps_degraded


@dataclass(frozen=True)
class Frame:
    frame_id: int
    ts: datetime
    description: str         # simulated video frame, written as text
    telemetry: Telemetry


@dataclass(frozen=True)
class Detection:
    kind: str                # vehicle | person | hazard
    category: str            # truck | van | car | suv | person | smoke | fire | open_door ...
    label: str               # human readable, e.g. "Blue Ford F150"
    zone: str                # main gate, garage, warehouse ...
    activity: str            # entering | exiting | parked | stationary | walking | climbing ...
    count: int = 1
    key: str = ""            # stable identity used for tracking, e.g. "blue ford f150"


@dataclass
class Alert:
    ts: datetime
    severity: str            # info | low | medium | high | critical
    rule: str
    kind: str                # security | safety | insight
    message: str
    recommendation: str
    frame_id: int
    zone: Optional[str] = None


@dataclass
class LogEntry:
    ts: datetime
    frame_id: int
    text: str                # "Blue Ford F150 spotted at garage, 12:00."
    key: str


@dataclass
class FrameResult:
    frame: Frame
    detections: list[Detection] = field(default_factory=list)
    logs: list[LogEntry] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)
