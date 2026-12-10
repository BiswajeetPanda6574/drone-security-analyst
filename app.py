"""Drone Security Analyst: one dashboard for simulated and real footage.

Run locally:  streamlit run app.py
Optional:     set GEMINI_API_KEY (env var or .streamlit/secrets.toml) to enable the vision model and chat.
"""

from __future__ import annotations

import os
from datetime import datetime, time, timedelta

import pandas as pd
import streamlit as st

from drone_analyst import DroneAnalystAgent, generate_day
from drone_analyst.ingest import (IMAGE_EXT, MAX_VIDEO_FRAMES, VIDEO_EXT, ZONES, IngestError, add_text_frame,
                                  analyse_frames, clamp_start, fits_in_day, next_start, prepare_image, sample_video)
from drone_analyst.llm import GeminiClient, describe
from drone_analyst.qa import answer, one_sentence_summary
from drone_analyst.scenario import DAY

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛰️", layout="wide")

SEV_BADGE = {"critical": "🔴 CRITICAL", "high": "🟠 HIGH", "medium": "🟡 MEDIUM", "low": "🔵 LOW", "info": "⚪ INFO"}
SEV_ORDER = ["info", "low", "medium", "high", "critical"]
EXAMPLE_QUESTIONS = [
    "What objects were in the video?",
    "Were there any midnight alerts?",
    "How many times did the truck enter?",
    "Show all truck events",
    "What happened between 02:00 and 03:00?",
    "Summarize the day",
]
EXAMPLE_FRAMES = [
    "Smoke rising from behind warehouse",
    "Person climbing perimeter fence",
    "Unknown white van enters through main gate",
    "Two people carrying boxes into warehouse",
]
MAX_FRAMES_PER_RUN = 24         # protects the API quota on a public deployment
MAX_FILE_MB = 50

# ------------------------------------------------------------------ session state
S = st.session_state


def load_demo():
    agent = DroneAnalystAgent()
    agent.run(generate_day())
    S.agent, S.uploads, S.chat, S.summary = agent, [], [], None
    S.reset_replay = True


def reset_session():
    S.agent, S.uploads, S.chat, S.summary = DroneAnalystAgent(), [], [], None
    S.reset_replay = True


if "agent" not in S:
    load_demo()
    S.ai_status = ""
agent: DroneAnalystAgent = S.agent


def api_key(ui_value: str) -> str:
    if ui_value.strip():
        return ui_value.strip()
    try:
        secret = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:           # no secrets file configured
        secret = ""
    return (secret or os.environ.get("GEMINI_API_KEY", "")).strip()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("🚁 Patrol controls")
    ui_key = st.text_input("Gemini API key", type="password", placeholder="optional",
                           help="Enables the vision model (video/image analysis) and LLM chat. "
                                "Without it, the app still runs on the simulated day and the frame index.")
    with st.expander("Model settings"):
        primary = st.text_input("Model", value="gemini-3.5-flash-lite")
        backups = st.text_input("Backup models (comma separated)", value="gemini-2.5-flash, gemini-2.5-flash-lite",
                                help="Tried in order if the main model is busy or unavailable.")
    key = api_key(ui_key)
    client = GeminiClient(key, models=[primary] + backups.split(","))

    if not key:
        st.caption("**AI engine:** ⚪ no key set. Rule-based mode.")
    else:
        st.caption(f"**AI engine:** {S.ai_status or '🔑 key found, not tested yet'}")
        if st.button("Test connection", width="stretch"):
            res = client.test_connection()
            S.ai_status = ("✅ " if res.ok else "⚠️ ") + describe(res)
            st.rerun()

    st.divider()
    st.button("▶️ Load simulated day", on_click=load_demo, width="stretch",
              help="Resets the session and replays a full 24h patrol (213 frames).")
    st.button("🔄 Reset session (empty)", on_click=reset_session, width="stretch",
              help="Clears everything so you can analyse your own footage from scratch.")
    st.divider()
    st.caption("Uploaded frames are sent to Google's Gemini API for captioning. "
               "Do not upload footage you are not allowed to share.")

# ------------------------------------------------------------------ header
st.title("🛰️ Drone Security Analyst")
st.caption("A docked drone patrols a property all day. The agent reads telemetry and video frames, remembers what it "
           "has seen across the whole day, raises alerts and indexes every frame for search.")

has_data = bool(agent.results)

# These containers always exist, so the tabs below keep the same position in the page whether or not the
# session has data. Otherwise Streamlit rebuilds the tabs and jumps back to the first one after an upload.
summary_box, replay_box, kpi_box = st.container(), st.container(), st.container()

with summary_box:
    if not has_data:
        st.info("The session is empty. Click **Load simulated day** in the sidebar, or use the **Upload & analyse** / "
                "**Inject text frame** tabs to add footage.")
    else:
        key_sig = (len(agent.results), len(agent.alerts), bool(key))
        if S.summary is None or S.summary[0] != key_sig:
            with st.spinner("Writing patrol summary..."):
                # Fail fast here: a busy model must never make the page hang. The user can retry with a button.
                quick = GeminiClient(key, models=[primary], retries_per_model=0, timeout=20)
                S.summary = (key_sig, one_sentence_summary(agent, quick))
        summ = S.summary[1]
        st.info(f"**Patrol summary.** {summ.text}")
        st.caption(f"{'🤖' if summ.engine == 'gemini' else '⚙️'} {summ.note}")
        if key and summ.engine != "gemini":
            st.button("↻ Retry AI summary", on_click=lambda: S.update(summary=None))

# ------------------------------------------------------------------ replay + KPIs
frames = pd.DataFrame(agent.index.frames_between("0000-01-01", "9999-12-31")) if has_data else pd.DataFrame()
alerts = pd.DataFrame(agent.index.alerts()) if has_data else pd.DataFrame()
now = datetime.combine(DAY, time(23, 59))
seen, seen_alerts = frames, alerts

if has_data:
    frames["ts"] = pd.to_datetime(frames["ts"])
    if not alerts.empty:
        alerts["ts"] = pd.to_datetime(alerts["ts"])
    if S.pop("reset_replay", False):
        S.pop("replay", None)
    with replay_box:
        replay_t = st.slider("Replay the day (drag to see what the agent knew at that moment)",
                             min_value=time(0, 0), max_value=time(23, 59), value=time(23, 59),
                             step=timedelta(minutes=1), format="HH:mm", key="replay",
                             help="Everything below is filtered to frames and alerts up to this time.")
    now = datetime.combine(DAY, replay_t)
    seen = frames[frames["ts"] <= now]
    seen_alerts = alerts[alerts["ts"] <= now] if not alerts.empty else alerts

    with kpi_box:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Frames indexed", len(seen))
        k2.metric("Objects tracked", len({t for t in agent.tracks if agent.tracks[t].first_seen <= now}))
        k3.metric("Alerts raised", len(seen_alerts))
        k4.metric("High or critical", int(seen_alerts["severity"].isin(["high", "critical"]).sum()) if len(seen_alerts) else 0)
        k5.metric("Drone battery", f"{seen.iloc[-1]['battery_pct']:.0f}%" if len(seen) else "n/a")
        if len(seen):
            last = seen.iloc[-1]
            st.caption(f"Latest frame ({last['ts']:%H:%M}, drone at {last['location']}): {last['description']}")

# ------------------------------------------------------------------ tabs
tab_alerts, tab_up, tab_inject, tab_logs, tab_index, tab_ask, tab_tele = st.tabs(
    ["🚨 Alerts", "📤 Upload & analyse", "✍️ Inject text frame", "📋 Logs & objects",
     "🔎 Frame index", "💬 Ask the agent", "📈 Telemetry"])

# ---- alerts
with tab_alerts:
    if not has_data or seen_alerts.empty:
        st.success("No alerts at this point in the day.")
    else:
        left, right = st.columns([5, 2])
        with right:
            floor = st.selectbox("Minimum severity", SEV_ORDER, index=0)
            kinds = st.multiselect("Type", ["security", "safety", "insight"], default=["security", "safety", "insight"])
        shown = seen_alerts[seen_alerts["severity"].map(SEV_ORDER.index) >= SEV_ORDER.index(floor)]
        shown = shown[shown["kind"].isin(kinds)].sort_values("ts", ascending=False)
        with left:
            if shown.empty:
                st.info("No alerts match these filters.")
            for _, a in shown.iterrows():
                with st.container(border=True):
                    st.markdown(f"**{SEV_BADGE[a['severity']]}** · {a['ts']:%H:%M} · `{a['rule']}` · frame {a['frame_id']}")
                    st.write(a["message"])
                    st.caption(f"Recommended action: {a['recommendation']}")

# ---- upload & analyse
with tab_up:
    st.write("Upload drone or security footage. Videos are sampled into frames, each frame is described by the "
             "vision model, and the descriptions go through the same detection, memory, alert and index pipeline "
             "as the simulated day.")
    if not key:
        st.warning("No Gemini API key is set, so frames will be indexed but **not analysed**. "
                   "Add a key in the sidebar to enable the vision model.")
    files = st.file_uploader("Images or videos", accept_multiple_files=True,
                             type=[e.lstrip(".") for e in sorted(IMAGE_EXT | VIDEO_EXT)])
    c1, c2, c3, c4 = st.columns(4)
    zone = c1.selectbox("Where is the drone?", ZONES, index=ZONES.index("main gate"),
                        help="Real footage has no telemetry, so you tell the agent the zone.")
    start_t = c2.time_input("Footage start time", value=next_start(agent).time(), step=60,
                            help="Rules treat 22:00-06:00 as after hours. Frames cannot be placed before existing ones.")
    step_s = c3.number_input("Seconds each frame represents", min_value=5, max_value=900, value=60, step=5,
                             help="60 means every sampled frame is one minute later than the previous one.")
    per_video = c4.slider("Frames per video", 2, MAX_VIDEO_FRAMES, 6)

    if st.button("🔍 Analyse footage", type="primary", disabled=not files):
        jpegs, problems = [], []
        for f in files:
            ext = os.path.splitext(f.name)[1].lower()
            if f.size > MAX_FILE_MB * 1024 * 1024:
                problems.append(f"{f.name}: larger than {MAX_FILE_MB} MB, skipped.")
                continue
            try:
                data = f.getvalue()
                jpegs.extend([prepare_image(data)] if ext in IMAGE_EXT else sample_video(data, f.name, per_video))
            except IngestError as e:
                problems.append(f"{f.name}: {e}")
        if len(jpegs) > MAX_FRAMES_PER_RUN:
            problems.append(f"Only the first {MAX_FRAMES_PER_RUN} frames were analysed per run.")
            jpegs = jpegs[:MAX_FRAMES_PER_RUN]
        start, moved = clamp_start(agent, datetime.combine(DAY, start_t))
        for p in problems:
            st.warning(p)
        if moved:
            st.info(f"Start time moved to {start:%H:%M} because the agent already has frames up to that point.")
        if jpegs and not fits_in_day(start, len(jpegs), int(step_s)):
            st.error("This footage would run past midnight. Choose an earlier start time or a smaller step.")
        elif jpegs:
            before = len(agent.alerts)
            bar = st.progress(0.0, text="Analysing frames...")
            done = analyse_frames(agent, client, jpegs, zone, start, int(step_s),
                                  progress=lambda i, n: bar.progress(i / n, text=f"Analysed {i} of {n} frames"))
            bar.empty()
            for d in done:
                r = d.result
                S.uploads.append({"jpeg": d.jpeg, "ts": r.frame.ts, "zone": zone, "caption": r.frame.description,
                                  "ok": d.analysed, "error": d.error, "model": d.model})
            good = sum(d.analysed for d in done)
            used = next((d.model for d in done if d.model), "")
            if key:
                S.ai_status = (f"✅ Connected ({used})" if good else f"⚠️ {done[0].error}")
            S.reset_replay = True
            S.last_new_alerts = [a.message for a in agent.alerts[before:]]
            S.last_run = (good, len(done))
            st.rerun()

    if S.get("last_run"):
        good, total = S.last_run
        (st.success if good == total else st.warning)(
            f"Analysed {good} of {total} frames. {total - good} could not be analysed and are flagged in Alerts."
            if good != total else f"Analysed and indexed {total} frames. See the Alerts, Logs and Ask tabs.")
        if S.get("last_new_alerts"):
            st.markdown("**New alerts from this upload**")
            for m in S.last_new_alerts:
                st.markdown(f"- {m}")

    if S.uploads:
        st.markdown("#### Analysed frames")
        cols = st.columns(3)
        for i, u in enumerate(S.uploads):
            with cols[i % 3]:
                st.image(u["jpeg"], width="stretch")
                badge = f"✅ {u['model']}" if u["ok"] else "⚠️ not analysed"
                st.caption(f"**{u['ts']:%H:%M}** · {u['zone']} · {badge}")
                st.write(u["caption"] if u["ok"] else f"_{u['error']}_")

# ---- inject text frame
with tab_inject:
    st.write("Describe a frame in plain text to test how the agent reacts, for example an emergency scenario. "
             "It runs through the same rules as everything else.")

    def _fill(text: str):
        S.inject_text = text

    st.caption("Quick examples:")
    ex_cols = st.columns(len(EXAMPLE_FRAMES))
    for c, ex in zip(ex_cols, EXAMPLE_FRAMES):
        c.button(ex, on_click=_fill, args=(ex,), key=f"exf_{ex}", width="stretch")
    text = st.text_area("Frame description", key="inject_text", height=80,
                        placeholder="e.g. Person climbing perimeter fence")
    ic1, ic2 = st.columns(2)
    zone_i = ic1.selectbox("Zone", ZONES, key="inject_zone")
    t_i = ic2.time_input("Time", value=next_start(agent).time(), step=60, key=f"inject_time_{len(agent.results)}")
    if st.button("➕ Add frame", type="primary"):
        try:
            ts, moved = clamp_start(agent, datetime.combine(DAY, t_i))
            if not fits_in_day(ts, 1, 0) or ts.date() != DAY:
                st.error("That would run past midnight.")
            else:
                before = len(agent.alerts)
                add_text_frame(agent, text, zone_i, ts)
                S.reset_replay = True
                S.inject_result = (f"Frame added at {ts:%H:%M}." + (" (Time adjusted to keep the timeline in order.)" if moved else ""),
                                   [a.message for a in agent.alerts[before:]])
                st.rerun()
        except IngestError as e:
            st.error(str(e))
    if S.get("inject_result"):
        msg, new = S.inject_result
        st.success(msg)
        for m in new:
            st.markdown(f"- 🚨 {m}")
        if not new:
            st.caption("No new alerts from this frame.")

# ---- logs & objects
with tab_logs:
    if not has_data:
        st.info("Nothing to show yet.")
    else:
        log = pd.DataFrame(agent.index.logs())
        if log.empty:
            st.info("No objects have been logged yet.")
        else:
            log["ts"] = pd.to_datetime(log["ts"])
            log = log[log["ts"] <= now]
            st.dataframe(log.assign(time=log["ts"].dt.strftime("%H:%M"))[["time", "text", "frame_id"]]
                         .rename(columns={"text": "log entry", "frame_id": "frame"}),
                         hide_index=True, width="stretch")
        objs = pd.DataFrame(agent.index.objects())
        if not objs.empty:
            st.markdown("**Objects tracked**")
            objs["first_seen"], objs["last_seen"] = objs["first_seen"].str[11:16], objs["last_seen"].str[11:16]
            visits = {t.label: t.visits for t in agent.tracks.values() if t.kind == "vehicle"}
            objs["visits"] = objs["label"].map(visits)
            st.dataframe(objs[["label", "kind", "frames", "first_seen", "last_seen", "visits"]],
                         hide_index=True, width="stretch")

# ---- frame index
with tab_index:
    if not has_data:
        st.info("Nothing indexed yet.")
    else:
        c1, c2, c3 = st.columns(3)
        obj = c1.text_input("Object (truck, van, person, smoke, f150...)", "")
        text_q = c2.text_input("Free text in frame description", "")
        window = c3.slider("Time window (hour of day)", 0, 24, (0, 24))
        rows = agent.index.frames_with_object(obj) if obj else agent.index.frames_between("0000-01-01", "9999-12-31")
        res = pd.DataFrame(rows)
        if text_q and not res.empty:
            res = res[res["description"].str.contains(text_q, case=False, regex=False)]
        if not res.empty:
            res["ts"] = pd.to_datetime(res["ts"])
            in_window = (res["ts"].dt.hour >= window[0]) & (res["ts"].dt.hour < window[1])
            res = res[(res["ts"] <= now) & in_window]
        st.write(f"**{len(res)} matching frames**")
        if not res.empty:
            res = res.assign(time=res["ts"].dt.strftime("%H:%M"))
            st.dataframe(res[["frame_id", "time", "location", "description", "altitude_m", "battery_pct", "status"]],
                         hide_index=True, width="stretch")

# ---- ask the agent
with tab_ask:
    st.write("Ask about anything the drone saw. With a Gemini key, answers are written by the model from the frame "
             "index (not from guesswork); without one, the index answers directly.")

    def _ask(q: str):
        a = answer(agent, client, q)
        S.chat += [("user", q, ""), ("assistant", a.text, a.note)]
        if key:
            S.ai_status = ("✅ " if a.engine == "gemini" else "⚠️ ") + a.note

    history = st.container()
    ecols = st.columns(3)
    for i, q in enumerate(EXAMPLE_QUESTIONS):
        ecols[i % 3].button(q, key=f"q{i}", on_click=_ask, args=(q,), width="stretch", disabled=not has_data)
    typed = st.chat_input("Ask a follow-up question about the patrol...", disabled=not has_data)
    if typed:
        _ask(typed)
    with history:
        if not S.chat:
            st.caption("No questions yet. Try one of the examples below.")
        for role, text_m, note in S.chat:
            with st.chat_message(role):
                st.markdown(text_m.replace("\n", "  \n"))
                if note:
                    st.caption(note)

# ---- telemetry
with tab_tele:
    if not has_data or seen.empty:
        st.info("No telemetry yet.")
    else:
        tele = seen.set_index("ts")[["battery_pct", "altitude_m"]]
        c1, c2 = st.columns(2)
        c1.markdown("**Battery %**")
        c1.line_chart(tele["battery_pct"])
        c2.markdown("**Altitude (m)**")
        c2.line_chart(tele["altitude_m"])
        by_hour = pd.DataFrame(agent.index.hourly_counts())
        st.markdown("**Alerts per hour**")
        st.bar_chart(by_hour.set_index("hour")["alerts"])

st.divider()
with st.expander("How it works"):
    st.markdown(
        "1. **Input:** a simulated day, uploaded images/video (sampled into frames), or typed frame descriptions.\n"
        "2. **Vision model (Gemini):** describes each real frame, given the drone's zone and time as telemetry context. "
        "If it is busy, the client retries, switches to a backup model, and finally marks the frame *not analysed* "
        "rather than inventing a description.\n"
        "3. **Detector:** turns descriptions into objects (type, colour, zone, activity).\n"
        "4. **Agent memory:** tracks each object across the whole timeline (visits, dwell time).\n"
        "5. **Rules:** raise alerts with a severity and a recommended action; cooldowns stop alert spam; "
        "cross-signal rules catch things like possible theft.\n"
        "6. **SQLite index:** every frame, detection, alert and log, queryable by time or object.\n"
        "7. **Chat and summary:** Gemini answers from a compact digest of the index plus an exact database lookup; "
        "without a key the index answers directly."
    )
