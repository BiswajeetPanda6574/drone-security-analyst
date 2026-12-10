"""Ingestion tests: synthetic images and videos, plus a scripted fake Gemini."""

from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from drone_analyst import DroneAnalystAgent
from drone_analyst.detector import extract
from drone_analyst.ingest import (IngestError, add_text_frame, analyse_frames, clamp_start,
                                  next_start, prepare_image, sample_video)
from drone_analyst.llm import GeminiClient
from drone_analyst.models import Frame, Telemetry

MIDNIGHT = datetime(2026, 12, 9)


def jpeg_bytes(w=1280, h=720, shade=100):
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), shade, np.uint8))
    assert ok
    return buf.tobytes()


def make_video(path, frames=60, fps=10):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(frames):
        vw.write(np.full((240, 320, 3), (i * 4) % 255, np.uint8))
    vw.release()
    return path.read_bytes()


def fake_gemini(*captions):
    """A GeminiClient whose network is a script of captions (or error tuples)."""
    queue = list(captions)

    def transport(url, headers, body, timeout):
        item = queue.pop(0)
        if isinstance(item, tuple):
            return item
        return 200, {"candidates": [{"content": {"parts": [{"text": item}]}}]}

    return GeminiClient("KEY", models=("m1",), transport=transport, sleep=lambda s: None, retries_per_model=0)


def frame(text, zone="main gate"):
    return Frame(1, MIDNIGHT, text, Telemetry(zone, 0, 0, 40, 80, "patrol"))


# ------------------------------------------------------------------ files
def test_prepare_image_downscales_large_images():
    out = prepare_image(jpeg_bytes(3000, 2000))
    img = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)
    assert max(img.shape[:2]) <= 768


def test_prepare_image_rejects_garbage_with_friendly_message():
    with pytest.raises(IngestError, match="not a readable image"):
        prepare_image(b"definitely not an image")


def test_sample_video_returns_requested_number_of_frames(tmp_path):
    data = make_video(tmp_path / "a.mp4")
    frames = sample_video(data, "a.mp4", max_frames=5)
    assert len(frames) == 5 and all(f[:2] == b"\xff\xd8" for f in frames)   # JPEG magic bytes


def test_sample_video_short_clip_never_returns_more_than_it_has(tmp_path):
    data = make_video(tmp_path / "s.mp4", frames=3)
    assert len(sample_video(data, "s.mp4", max_frames=12)) <= 3


def test_sample_video_rejects_unreadable_file():
    with pytest.raises(IngestError, match="Could not read that video"):
        sample_video(b"not a video", "x.mp4")


# ------------------------------------------------------------------ timeline
def test_timeline_starts_at_midnight_when_empty_and_never_goes_backwards():
    a = DroneAnalystAgent()
    assert next_start(a) == MIDNIGHT
    add_text_frame(a, "Person standing near main gate", "main gate", MIDNIGHT + timedelta(minutes=30))
    start, clamped = clamp_start(a, MIDNIGHT)               # asks for a time in the past
    assert start == MIDNIGHT + timedelta(minutes=31) and clamped


def test_inject_text_frame_runs_rules():
    a = DroneAnalystAgent()
    r = add_text_frame(a, "Smoke rising from behind warehouse", "warehouse", MIDNIGHT + timedelta(hours=12))
    assert any(al.rule == "hazard" and al.severity == "critical" for al in r.alerts)


def test_empty_text_frame_rejected():
    with pytest.raises(IngestError):
        add_text_frame(DroneAnalystAgent(), "   ", "main gate", MIDNIGHT)


# ------------------------------------------------------------------ vision model path
def test_vlm_captions_flow_into_alerts_and_index():
    a = DroneAnalystAgent()
    client = fake_gemini("A hooded person is standing in the dark holding a crowbar.", "no activity")
    out = analyse_frames(a, client, [jpeg_bytes(), jpeg_bytes()], "main gate", MIDNIGHT + timedelta(minutes=15))
    assert [o.analysed for o in out] == [True, True]
    rules = {al.rule for al in a.alerts}
    assert {"suspicious_item", "person_after_hours"} <= rules
    assert a.index.search_text("crowbar")


def test_frames_are_spaced_by_step_seconds():
    a = DroneAnalystAgent()
    analyse_frames(a, fake_gemini("no activity", "no activity", "no activity"), [jpeg_bytes()] * 3,
                   "garage", MIDNIGHT, step_s=90)
    assert [r.frame.ts for r in a.results] == [MIDNIGHT + timedelta(seconds=90 * i) for i in range(3)]


def test_loitering_detected_over_consecutive_vlm_frames():
    a = DroneAnalystAgent()
    caps = ["A person is standing near the main gate."] * 3
    analyse_frames(a, fake_gemini(*caps), [jpeg_bytes()] * 3, "main gate", MIDNIGHT + timedelta(minutes=15), step_s=60)
    loiter = [al for al in a.alerts if al.rule == "loitering"]
    assert len(loiter) == 1                       # raised once, not on every frame
    assert a.tracks["person@main gate"].visits == 1


def test_503_outage_marks_frame_unanalysed_instead_of_inventing_a_caption():
    a = DroneAnalystAgent()
    client = fake_gemini((503, {"error": {"message": "high demand", "status": "UNAVAILABLE"}}))
    out = analyse_frames(a, client, [jpeg_bytes()], "main gate", MIDNIGHT)
    assert not out[0].analysed and "server busy" in out[0].error
    assert a.results[0].detections == []                       # nothing invented
    gap = [al for al in a.alerts if al.rule == "analysis_gap"]
    assert gap and "not analysed" in gap[0].message and "key" not in gap[0].message.lower()


def test_no_key_still_indexes_frames_as_unanalysed():
    a = DroneAnalystAgent()
    out = analyse_frames(a, None, [jpeg_bytes()], "garage", MIDNIGHT)
    assert not out[0].analysed and a.index.stats()["frames"] == 1


def test_progress_callback_reports_each_frame():
    seen = []
    analyse_frames(DroneAnalystAgent(), fake_gemini("no activity", "no activity"), [jpeg_bytes()] * 2,
                   "garage", MIDNIGHT, progress=lambda i, n: seen.append((i, n)))
    assert seen == [(1, 2), (2, 2)]


# ------------------------------------------------------------------ detector vocabulary
def test_hooded_person_with_crowbar():
    dets = extract(frame("A hooded person is standing in the dark holding a crowbar."))
    assert ("person", "Hooded person", "stationary") in [(d.kind, d.label, d.activity) for d in dets]
    assert any(d.category == "suspicious_item" and d.label == "Crowbar" for d in dets)


def test_person_standing_next_to_parked_vehicle_gets_the_right_activity_each():
    dets = extract(frame("A drone view of a parked vehicle and a person standing on the ground."))
    by_kind = {d.kind: d.activity for d in dets}
    assert by_kind == {"vehicle": "parked", "person": "stationary"}


def test_vehicles_do_not_carry_and_people_do_not_park():
    dets = extract(frame("Warehouse door open; two people loading boxes into white van"))
    acts = {d.kind: d.activity for d in dets if d.kind != "hazard"}
    assert acts["person"] == "carrying" and acts["vehicle"] != "carrying"


# ------------------------------------------------------------------ timeline limits
def test_fits_in_day_rejects_clips_that_cross_midnight():
    from drone_analyst.ingest import fits_in_day
    assert fits_in_day(MIDNIGHT + timedelta(hours=23, minutes=50), 12, 60) is False   # ends 00:01 next day
    assert fits_in_day(MIDNIGHT + timedelta(hours=23, minutes=50), 5, 60) is True     # ends 23:54
    assert fits_in_day(MIDNIGHT + timedelta(hours=23), 5, 60) is True
