"""Tests for the Drone Security Analyst. Run with:  python -m pytest -v"""

from datetime import datetime

import pytest

from drone_analyst import DroneAnalystAgent, generate_day
from drone_analyst.detector import extract
from drone_analyst.models import Frame, Telemetry

DAY = datetime(2026, 12, 9)


def at(h, m=0):
    return DAY.replace(hour=h, minute=m)


def make_frame(text, h=12, m=0, zone="main gate", battery=80.0, altitude=40.0, status="patrol", fid=1):
    return Frame(fid, at(h, m), text, Telemetry(zone, 0.0, 0.0, altitude, battery, status))


@pytest.fixture(scope="module")
def agent():
    a = DroneAnalystAgent()
    a.run(generate_day())
    return a


def alerts_for(agent, rule):
    return [a for a in agent.alerts if a.rule == rule]


# ---------------------------------------------------------------- detection / logging
def test_truck_logged_correctly():
    dets = extract(make_frame("Blue Ford F150 parked at garage", zone="garage"))
    assert len(dets) == 1
    d = dets[0]
    assert (d.kind, d.category, d.label, d.zone, d.activity) == ("vehicle", "truck", "Blue Ford F150", "garage", "parked")


def test_parked_truck_is_logged_once_per_visit_not_every_frame(agent):
    parked = [l for l in agent.logs if l.key == "blue ford f150" and "parked" in l.text]
    assert len(parked) == 2          # one per visit, not a heartbeat


def test_midnight_query_does_not_return_whole_night(agent):
    answer = agent.ask("show person events at midnight")
    assert "main gate" in answer and "perimeter fence" not in answer


def test_truck_log_line_matches_brief_format(agent):
    lines = [l.text for l in agent.logs if l.key == "blue ford f150"]
    assert "Blue Ford F150 parked at garage, 12:00." in lines


def test_two_people_counted():
    d = [x for x in extract(make_frame("two people carrying boxes into warehouse")) if x.kind == "person"][0]
    assert d.count == 2 and d.zone == "warehouse"


def test_negated_smoke_is_not_detected():
    assert extract(make_frame("Smoke dissipated near warehouse; no flames visible")) == []


def test_empty_patrol_frame_has_no_detections():
    assert extract(make_frame("Patrol view of garage; no activity")) == []


# ---------------------------------------------------------------- alerts that must fire
def test_alert_raised_at_midnight_for_loitering_person(agent):
    hits = [a for a in alerts_for(agent, "loitering") if a.ts.hour == 0]
    assert hits, "no loitering alert around midnight"
    assert hits[0].severity == "high"
    assert hits[0].message == "Person loitering at main gate, 00:01."


def test_fence_climb_is_critical_intrusion(agent):
    hit = alerts_for(agent, "intrusion")[0]
    assert hit.severity == "critical" and hit.zone == "perimeter fence" and hit.ts.hour == 2


def test_unknown_van_flagged_after_hours(agent):
    hit = alerts_for(agent, "unknown_vehicle_after_hours")[0]
    assert "White van" in hit.message and hit.ts.hour == 3


def test_smoke_is_critical_safety_alert(agent):
    hit = alerts_for(agent, "hazard")[0]
    assert hit.severity == "critical" and hit.kind == "safety" and "warehouse" in hit.message


def test_repeat_visit_insight_for_known_truck(agent):
    hit = alerts_for(agent, "repeat_visits")[0]
    assert hit.severity == "info" and "2 times" in hit.message


def test_drone_health_alerts(agent):
    rules = {a.rule for a in agent.alerts}
    assert {"gps_degraded", "altitude_out_of_range", "battery_low"} <= rules


def test_after_hours_loading_near_unknown_van_is_suspected_theft(agent):
    hit = alerts_for(agent, "suspected_theft")[0]
    assert hit.severity == "critical" and hit.zone == "warehouse" and hit.ts.hour == 3


def test_suv_idling_is_not_classified_as_running(agent):
    lines = [l.text for l in agent.logs if l.key == "black suv"]
    assert lines == ["Black SUV idling at main gate, 23:40."]


# ---------------------------------------------------------------- false positives
def test_daytime_delivery_person_raises_no_security_alert(agent):
    noon = [a for a in agent.alerts if 10 <= a.ts.hour < 11 and a.kind == "security"]
    assert noon == []


def test_known_truck_never_flagged_unknown(agent):
    assert not [a for a in alerts_for(agent, "unknown_vehicle_after_hours") if "F150" in a.message]


def test_evening_camry_before_22h_not_flagged(agent):
    assert not [a for a in agent.alerts if "Camry" in a.message and a.rule != "repeat_visits"]


def test_cooldown_prevents_alert_spam(agent):
    loiter = alerts_for(agent, "loitering")
    assert len(loiter) == 1, "one loitering episode should raise one alert"


# ---------------------------------------------------------------- memory across the day
def test_truck_visit_count_spans_whole_day(agent):
    assert agent.tracks["blue ford f150"].visits == 2


def test_each_vehicle_is_a_separate_track(agent):
    keys = {k for k, t in agent.tracks.items() if t.kind == "vehicle"}
    assert keys == {"white van", "blue ford f150", "red toyota camry", "black suv"}


# ---------------------------------------------------------------- index queries
def test_query_by_object_truck(agent):
    rows = agent.index.frames_with_object("truck")
    assert rows and all("F150" in r["object"] for r in rows)
    assert min(r["ts"] for r in rows).startswith("2026-12-09T07:55")


def test_query_by_vehicle_category_covers_all_vehicles(agent):
    labels = {r["object"] for r in agent.index.frames_with_object("vehicles")}
    assert {"White van", "Blue Ford F150", "Red Toyota Camry", "Black SUV"} <= labels


def test_query_by_time_window(agent):
    rows = agent.index.frames_between(at(0, 0), at(0, 10))
    assert rows and all("2026-12-09T00:" in r["ts"] for r in rows)
    assert any("main gate" in r["description"] for r in rows)


def test_free_text_search(agent):
    rows = agent.index.search_text("smoke")
    assert rows and all("moke" in r["description"] for r in rows)


def test_index_holds_every_frame(agent):
    assert agent.index.stats()["frames"] == len(agent.results)


# ---------------------------------------------------------------- Q&A and summary
def test_qa_show_all_truck_events(agent):
    answer = agent.ask("show all truck events")
    assert "Blue Ford F150" in answer and "12:00" in answer


def test_qa_how_many_times_truck_entered(agent):
    assert "2 times" in agent.ask("How many times did the truck enter?")


def test_qa_what_objects_in_video(agent):
    answer = agent.ask("What objects were in the video?")
    assert "White van" in answer and "Blue Ford F150" in answer and "Person" in answer


def test_qa_time_window(agent):
    answer = agent.ask("what happened between 02:00 and 03:00")
    assert "climbing perimeter fence" in answer


def test_qa_midnight_person(agent):
    assert "main gate" in agent.ask("show person events at midnight")


def test_summary_mentions_key_facts(agent):
    s = agent.summary()
    assert "213 frames" in s and "Blue Ford F150 (2 visits)" in s and "Smoke" in s


def test_unanswerable_question_is_handled_gracefully(agent):
    assert "could not match" in agent.ask("zzzz qqqq")
