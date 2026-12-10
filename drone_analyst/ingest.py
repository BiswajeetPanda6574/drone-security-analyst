"""Turns uploaded images / video / typed text into Frames the agent can process.

Real footage has no telemetry, so the operator supplies a start time, a zone, and how much
simulated time each sampled frame represents. The vision model gets that context as telemetry.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Optional

import cv2
import numpy as np

from .agent import DroneAnalystAgent
from .llm import GeminiClient, LLMResult, image_part, text_part
from .models import Frame, FrameResult, Telemetry
from .scenario import DAY, ZONE_COORDS

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
MAX_SIDE = 768            # keep uploads small and fast; enough detail for scene description
MAX_VIDEO_FRAMES = 12

ZONES = [z for z in ZONE_COORDS if z != "dock station"]

CAPTION_SYSTEM = (
    "You are the vision module of a drone security analyst. Describe ONLY what is visible in this one frame, "
    "in one or two short, factual sentences. Rules:\n"
    "- Vehicles: give colour, make and model if recognisable, and type (truck, van, car, SUV, motorcycle, bus), "
    "and what it is doing (entering, exiting, parked, idling).\n"
    "- People: say how many, what they are doing (standing, walking, running, climbing, carrying items), and name any "
    "notable item they hold (for example crowbar, bolt cutters, weapon).\n"
    "- Hazards: mention smoke, fire, an open door or a broken lock if visible.\n"
    "- Say where it is if a place is obvious (main gate, garage, warehouse, parking lot, perimeter fence, back yard, "
    "office entrance); otherwise do not guess.\n"
    "- Do not speculate about intent and do not mention the camera. If nothing notable is visible, reply exactly: no activity.\n"
    "Plain text only."
)


class IngestError(Exception):
    """A problem with the uploaded file that the user can fix (message is safe to show)."""


@dataclass
class IngestedFrame:
    result: FrameResult
    jpeg: Optional[bytes]
    analysed: bool
    error: str = ""
    model: str = ""


# ---------------------------------------------------------------------- reading files
def _encode(img: np.ndarray) -> bytes:
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise IngestError("Could not process that image.")
    return buf.tobytes()


def prepare_image(data: bytes) -> bytes:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IngestError("That file is not a readable image (try JPG, PNG or WEBP).")
    return _encode(img)


def sample_video(data: bytes, filename: str, max_frames: int = 8) -> list[bytes]:
    """Return up to `max_frames` JPEGs spread evenly across the video."""
    max_frames = max(1, min(max_frames, MAX_VIDEO_FRAMES))
    suffix = os.path.splitext(filename)[1].lower() or ".mp4"
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "clip" + suffix)
        with open(path, "wb") as fh:
            fh.write(data)
        cap = cv2.VideoCapture(path)
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if not cap.isOpened() or total <= 0:
                raise IngestError("Could not read that video. Try an MP4 (H.264) file.")
            n = min(max_frames, total)
            positions = sorted({int(total * (i + 0.5) / n) for i in range(n)})
            out = []
            for pos in positions:
                cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
                ok, frame = cap.read()
                if ok and frame is not None:
                    out.append(_encode(frame))
        finally:
            cap.release()
    if not out:
        raise IngestError("The video opened but no frames could be read. Try re-exporting it as MP4 (H.264).")
    return out


# ---------------------------------------------------------------------- timeline
def next_start(agent: DroneAnalystAgent) -> datetime:
    """Earliest time a new frame may be placed: one minute after the last frame, or midnight if empty."""
    if agent.results:
        return agent.results[-1].frame.ts + timedelta(minutes=1)
    return datetime(DAY.year, DAY.month, DAY.day)


def clamp_start(agent: DroneAnalystAgent, requested: Optional[datetime]) -> "tuple[datetime, bool]":
    """The agent keeps a single chronological memory, so frames cannot be inserted in the past."""
    floor = next_start(agent)
    if requested is None or requested < floor:
        return floor, requested is not None and requested < floor
    return requested, False


def fits_in_day(start: datetime, n_frames: int, step_s: int) -> bool:
    """The dashboard timeline is one calendar day, so a clip must not run past midnight."""
    end = start + timedelta(seconds=max(0, n_frames - 1) * step_s)
    return end.date() == start.date()


def _telemetry(agent: DroneAnalystAgent, zone: str) -> Telemetry:
    x, y = ZONE_COORDS.get(zone, (0.0, 0.0))
    battery = agent.results[-1].frame.telemetry.battery_pct if agent.results else 80.0
    return Telemetry(zone, x, y, 40.0, battery, "patrol")


def _new_frame(agent: DroneAnalystAgent, ts: datetime, description: str, zone: str) -> Frame:
    return Frame(len(agent.results) + 1, ts, description, _telemetry(agent, zone))


# ---------------------------------------------------------------------- captioning
def caption_jpeg(client: GeminiClient, jpeg: bytes, zone: str, ts: datetime) -> LLMResult:
    context = f"Drone telemetry: position {zone}, local time {ts:%H:%M}, altitude 40 m."
    return client.generate([text_part(context), image_part(jpeg, "image/jpeg")], system=CAPTION_SYSTEM,
                           temperature=0.1, max_output_tokens=300)


def analyse_frames(
    agent: DroneAnalystAgent,
    client: Optional[GeminiClient],
    jpegs: list[bytes],
    zone: str,
    start: datetime,
    step_s: int = 60,
    progress: Optional[Callable[[int, int], None]] = None,
) -> list[IngestedFrame]:
    """Caption each image and push it through the agent, in time order."""
    out: list[IngestedFrame] = []
    for i, jpeg in enumerate(jpegs):
        ts = start + timedelta(seconds=i * step_s)
        if client is not None and client.configured:
            res = caption_jpeg(client, jpeg, zone, ts)
        else:
            res = LLMResult(False, error="no Gemini API key configured")
        if res.ok:
            description, analysed, error, model = res.text.strip(), True, "", res.model
        else:
            # Honest fallback: never invent a description. Mark the gap and let a rule report it.
            description, analysed, error, model = f"[unanalysed] {res.error}", False, res.error, ""
        result = agent.process(_new_frame(agent, ts, description, zone))
        out.append(IngestedFrame(result, jpeg, analysed, error, model))
        if progress:
            progress(i + 1, len(jpegs))
    return out


def add_text_frame(agent: DroneAnalystAgent, text: str, zone: str, ts: datetime) -> FrameResult:
    text = text.strip()
    if not text:
        raise IngestError("Type a description for the frame first.")
    ts, _ = clamp_start(agent, ts)
    return agent.process(_new_frame(agent, ts, text, zone))
