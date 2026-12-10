"""Question answering and summaries grounded in the agent's own index.

The LLM never sees raw video, only the structured log the pipeline already built. That keeps
answers checkable ("grounded") and keeps the prompt small. If the LLM is unavailable, the
deterministic index answer is used and the user is told why.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .agent import DroneAnalystAgent
from .llm import GeminiClient

MAX_ALERTS = 40
MAX_LOGS = 80
MAX_FRAMES = 80

QA_SYSTEM = (
    "You are the analyst for a drone security system. Answer the owner's question using ONLY the log below. "
    "If the log does not contain the answer, say you cannot tell from the footage. Never invent objects, "
    "times or counts. Quote times as HH:MM. Be concise: at most four sentences or a short bullet list. "
    "The 'Index lookup' section is an exact database answer; trust it for counts and times."
)
SUMMARY_SYSTEM = (
    "You write one-sentence patrol summaries for a property owner. Use ONLY the log below. "
    "Write exactly one sentence of at most 40 words. Lead with the most serious events. No preamble."
)


@dataclass
class Answer:
    text: str
    engine: str          # "gemini" or "index"
    note: str = ""       # honest explanation when we fell back


def build_context(agent: DroneAnalystAgent) -> str:
    """Compact, factual digest of everything the agent knows."""
    if not agent.results:
        return "No frames have been processed."
    first, last = agent.results[0].frame.ts, agent.results[-1].frame.ts
    lines = [f"LOG COVERS {first:%H:%M}-{last:%H:%M}; {len(agent.results)} frames; {len(agent.alerts)} alerts."]

    lines.append("\nTRACKED OBJECTS:")
    for t in agent.tracks.values():
        extra = f", {t.visits} visit(s)" if t.kind == "vehicle" else ""
        lines.append(f"- {t.label}: first {t.first_seen:%H:%M}, last {t.last_seen:%H:%M}{extra}")

    lines.append("\nALERTS (time, severity, message):")
    for a in agent.alerts[:MAX_ALERTS]:
        lines.append(f"- {a.ts:%H:%M} [{a.severity.upper()}] {a.message}")

    lines.append("\nEVENT LOG:")
    for l in agent.logs[:MAX_LOGS]:
        lines.append(f"- {l.text}")

    lines.append("\nNOTABLE FRAMES (time, zone, description):")
    shown, prev = 0, None
    for r in agent.results:
        if not r.detections and not r.frame.description.startswith("[unanalysed]"):
            continue
        key = r.frame.description
        if key == prev:                    # collapse runs of identical frames
            continue
        prev = key
        lines.append(f"- {r.frame.ts:%H:%M} {r.frame.telemetry.location}: {key}")
        shown += 1
        if shown >= MAX_FRAMES:
            break
    return "\n".join(lines)


def answer(agent: DroneAnalystAgent, client: Optional[GeminiClient], question: str) -> Answer:
    question = question.strip()
    index_answer = agent.ask(question)
    if client is None or not client.configured:
        return Answer(index_answer, "index", "Answered from the frame index (no Gemini key set).")

    lookup = "" if index_answer.startswith("I could not match") else index_answer
    prompt = (f"{build_context(agent)}\n\nINDEX LOOKUP FOR THIS QUESTION:\n{lookup or '(no direct match)'}\n\n"
              f"QUESTION: {question}")
    res = client.ask_text(prompt, system=QA_SYSTEM, temperature=0.1, max_output_tokens=600)
    if res.ok:
        note = f"Answered by {res.model}" + (" (backup model)" if res.used_backup else "")
        return Answer(res.text, "gemini", note + ", grounded on the frame index.")
    return Answer(index_answer, "index", f"Gemini unavailable ({res.error}) - answered from the frame index instead.")


def one_sentence_summary(agent: DroneAnalystAgent, client: Optional[GeminiClient]) -> Answer:
    if not agent.results:
        return Answer("No frames processed yet.", "index")
    fallback = agent.summary()
    if client is None or not client.configured:
        return Answer(fallback, "index", "Rule-based summary (no Gemini key set).")
    res = client.ask_text(build_context(agent), system=SUMMARY_SYSTEM, temperature=0.2, max_output_tokens=200)
    if res.ok:
        return Answer(res.text, "gemini", f"Summarised by {res.model}.")
    return Answer(fallback, "index", f"Gemini unavailable ({res.error}) - rule-based summary shown.")
