# Drone Security Analyst Agent

**Deployed link:** https://drone-security-analystt.streamlit.app/

A docked drone patrols one property every day. This agent ingests its telemetry and video frames,
remembers what it has seen across the whole day, raises security and safety alerts with recommended
actions, and indexes every frame so you can search by time or object and ask follow-up questions.

It works on three kinds of input: a **simulated 24-hour patrol**, **uploaded images and video**
(described by Gemini's vision model), and **typed frame descriptions** for testing emergencies.

## Run it
```bash
pip install -r requirements.txt
python -m pytest -q                 # all tests, no API key or network needed
streamlit run app.py                # dashboard at http://localhost:8501
```

## Gemini (optional but recommended)
The app runs without a key: the simulated day, alerts, index and rule-based Q&A all work.
A key adds video/image analysis, LLM-written answers and an AI summary.

Provide the key in any one of these ways (checked in this order):
1. the sidebar box in the app
2. `.streamlit/secrets.toml` containing `GEMINI_API_KEY = "..."` (see `secrets.toml.example`)
3. the `GEMINI_API_KEY` environment variable

**Never commit your key.** `.gitignore` already excludes `secrets.toml` and `.env`.
Then click **Test connection** in the sidebar. The default model is `gemini-3.5-flash-lite`, with
`gemini-2.5-flash` and `gemini-2.5-flash-lite` as backups; change them under *Model settings*.

## Pipeline
```
 simulated day | uploaded image/video | typed text
        |               |  sampled into frames, described by Gemini (telemetry given as context)
        v               v
   frame text -> detector (objects) -> agent memory (tracks across the day)
        -> rules (alerts + recommendations) -> SQLite index (frames, detections, alerts, logs)
                                                   -> dashboard / grounded chat / summary
```

| File | Job |
|---|---|
| `drone_analyst/scenario.py` | Deterministic simulated day: 213 frames, telemetry, scripted incidents |
| `drone_analyst/llm.py` | Gemini REST client: retries, backup models, honest error messages, key never logged |
| `drone_analyst/ingest.py` | Image/video upload: frame sampling, VLM captioning, timeline handling |
| `drone_analyst/detector.py` | Frame text -> structured objects (type, colour, zone, activity, suspicious items) |
| `drone_analyst/rules.py` | Alert rules (small testable functions) and the `Track` memory model |
| `drone_analyst/agent.py` | Runs the pipeline, keeps memory, writes logs, rule-based Q&A, summary |
| `drone_analyst/qa.py` | LLM answers grounded on the index, with automatic fallback |
| `drone_analyst/index.py` | SQLite (+FTS5) index: query by time, object, free text |
| `app.py` | Streamlit dashboard |

## Reliability decisions
- **A busy model is not a bad key.** 503/429 are retried with backoff, then the next backup model is tried.
  Only a genuinely rejected key is reported as a key problem.
- **No invented captions.** If the vision model cannot be reached, the frame is stored as *not analysed* and a
  low-severity `analysis_gap` alert says so, instead of guessing a description.
- **Alerts have cooldowns**, so one loitering episode raises one alert, not one per frame.
- **Chat is grounded.** Gemini sees a compact digest of the index plus an exact database lookup, and is told to answer
  only from it. If Gemini is unavailable, the index answers directly and the UI says why.
- **Page load never hangs on the API.** The startup summary fails fast and has a retry button.

## Simulated scenario
Midnight loiterer at the gate, fence climb at 02:10, unknown van loading boxes at the warehouse at 03:20 (raises a
combined possible-theft alert), staff Ford F150 visiting twice, daytime delivery (must NOT alert), GPS loss, wind
gust, smoke at the warehouse, evening visitor (must NOT alert), unknown SUV idling at the gate at 23:40.

## Limits (be upfront about these in the report)
- The simulated day is scripted, so rule performance there is a demonstration, not a benchmark.
- Real-footage quality depends on the vision model's captions and on the zone/time the operator supplies, because
  uploaded clips carry no telemetry.
- Objects are re-identified across frames by their description (colour, make, type), not by visual tracking.
- One single-day timeline per session; the index is in memory, so it resets when the session ends.
