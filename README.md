# Drone Security Analyst Agent

**Live app:** https://drone-security-analystt.streamlit.app/
**Code:** https://github.com/BiswajeetPanda6574/drone-security-analyst

Built for the FlytBase agentic AI engineer assignment.

A docked drone patrols one property every day. This agent ingests its telemetry and video frames,
remembers what it has seen across the whole day, raises prioritised security and safety alerts with
recommended actions, and indexes every frame so you can search by time or object and ask follow-up questions.

It works on three kinds of input:
- a **simulated 24-hour patrol** (213 frames with telemetry and scripted incidents)
- **uploaded images and video**, described by Gemini's vision model
- **typed frame descriptions**, for testing emergencies

## Features
- Per-object memory across the whole timeline (vehicle visits, how long a person has been standing in one zone)
- Ten transparent alert rules with five severity levels (`info`, `low`, `medium`, `high`, `critical`) and a recommended action for each
- Frame index in SQLite with FTS5 full-text search: query by time window, object, or free text
- One-sentence AI patrol summary and grounded follow-up Q&A
- Dashboard with alerts, upload and analyse, text-frame injection, logs and objects, frame index, chat, telemetry, and a replay slider

## Results on the simulated day
- 213 frames, 114 detections, 22 log entries, 16 alerts (3 critical, 5 high, 7 medium, 1 info)
- Benign events correctly raise no security alert: the daytime delivery, the early-evening visitor, and the known staff truck
- 75 automated tests pass offline in about a second

These results show behaviour on a scripted scenario. They are not a precision/recall benchmark.

## Run it
```bash
pip install -r requirements.txt
python -m pytest -q                 # 75 tests, no API key or network needed
streamlit run app.py                # dashboard at http://localhost:8501
```

## Gemini (optional but recommended)
The app runs without a key: the simulated day, alerts, index and rule-based Q&A all work.
A key adds video/image analysis, LLM-written answers and an AI summary.

Provide the key in any one of these ways (checked in this order):
1. the sidebar box in the app
2. `.streamlit/secrets.toml` containing `GEMINI_API_KEY = "..."` (see `.streamlit/secrets.toml.example`)
3. the `GEMINI_API_KEY` environment variable

On Streamlit Community Cloud, add `GEMINI_API_KEY` under the app's **Secrets** settings.

**Never commit your key.** `.gitignore` already excludes `secrets.toml` and `.env`.
Then click **Test connection** in the sidebar. The default model is `gemini-3.5-flash-lite`, with
`gemini-2.5-flash` and `gemini-2.5-flash-lite` as backups; change them under *Model settings*.

## Things to try
- Click **Load simulated day**, then open **Alerts** and move the replay slider
- Upload an image or short clip in **Upload & analyse**
- In **Inject text frame**, type something like `Person with a crowbar at the perimeter fence` at an after-hours time
- In **Ask the agent**: "What happened between 02:00 and 03:00?", "Show all truck events", "Any suspicious vehicles at night?"

## Pipeline
```
 simulated day | uploaded image/video | typed text
        |               |  sampled into frames, described by Gemini (telemetry given as context)
        v               v
   frame text -> detector (objects) -> agent memory (tracks across the day)
        -> rules (alerts + recommendations) -> SQLite index (frames, detections, alerts, logs)
                                                   -> dashboard / grounded chat / summary
```

The design principle: **the vision model describes, deterministic code decides.** The language model never
decides whether to raise an alert, so the alert logic is auditable and testable offline.

| File | Job |
|---|---|
| `drone_analyst/scenario.py` | Deterministic simulated day: 213 frames, telemetry, scripted incidents |
| `drone_analyst/llm.py` | Gemini REST client: retries, backup models, honest error messages, key never logged |
| `drone_analyst/ingest.py` | Image/video upload: frame sampling (OpenCV), VLM captioning, timeline handling |
| `drone_analyst/detector.py` | Frame text -> structured objects (type, colour, zone, activity, suspicious items) |
| `drone_analyst/rules.py` | Alert rules (small testable functions) and the `Track` memory model |
| `drone_analyst/agent.py` | Runs the pipeline, keeps memory, writes logs, rule-based Q&A, summary |
| `drone_analyst/qa.py` | LLM answers grounded on the index, with automatic fallback |
| `drone_analyst/index.py` | SQLite (+FTS5) index: query by time, object, free text |
| `app.py` | Streamlit dashboard |
| `tests/` | 75 tests: pipeline (33), ingest (18), LLM client (13), Q&A (11) |

## Reliability decisions
- **A busy model is not a bad key.** 503/429 are retried with backoff, then the next backup model is tried.
  Only a genuinely rejected key is reported as a key problem.
- **No invented captions.** If the vision model cannot be reached, the frame is stored as *not analysed* and a
  low-severity `analysis_gap` alert says so, instead of guessing a description.
- **Alerts have cooldowns** (30 minutes per rule and object or zone), so one loitering episode raises one alert, not one per frame.
- **Chat is grounded.** Gemini sees a compact digest of the index plus an exact database lookup, and is told to answer
  only from it. If Gemini is unavailable, the index answers directly and the UI says why.
- **Page load never hangs on the API.** The startup summary fails fast and has a retry button.
- **Input limits** (50 MB per file, up to 12 frames per video, 24 frames per run) protect the API quota on a public deployment.

## Simulated scenario
Midnight loiterer at the gate, fence climb at 02:10, unknown van loading boxes at the warehouse at 03:20 (raises a
combined possible-theft alert), staff Ford F150 visiting twice, daytime delivery (must NOT alert), GPS loss, wind
gust, smoke at the warehouse, evening visitor (must NOT alert), unknown SUV idling at the gate at 23:40.

## Assumptions
- After hours is 22:00 to 06:00
- The Ford F150 is configured as a known vehicle; any other vehicle after hours is treated as unrecognised
- Uploaded clips carry no telemetry, so the operator supplies the zone, start time, and seconds of patrol per sampled frame

## Limits
- The simulated day is scripted, so rule performance there is a demonstration, not a benchmark.
- Real-footage quality depends on the vision model's captions and on the zone and time the operator supplies, because
  uploaded clips carry no telemetry. A wrong caption can still cause a wrong alert.
- Objects are re-identified across frames by their description (colour, make, type), not by visual tracking.
- One single-day timeline per session; the index is in memory, so it resets when the session ends.

## Next steps
- Measure alert precision and recall on a labelled clip set
- Replace text-based identity with visual embeddings
- Make zones, known vehicles, after-hours schedule and thresholds configurable per property
- Edge triage and streaming ingestion for a fleet of docked drones

## Tech
Python, Streamlit, SQLite (FTS5), OpenCV (headless), Google Gemini API, pytest.
