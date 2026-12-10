"""Grounded Q&A tests with a scripted Gemini. Verifies what is SENT, not only what comes back."""

import pytest

from drone_analyst import DroneAnalystAgent, generate_day
from drone_analyst.llm import GeminiClient
from drone_analyst.qa import answer, build_context, one_sentence_summary


@pytest.fixture(scope="module")
def agent():
    a = DroneAnalystAgent()
    a.run(generate_day())
    return a


class Spy:
    """Fake Gemini transport that records prompts and replies from a queue."""

    def __init__(self, *replies):
        self.replies, self.bodies = list(replies), []

    def __call__(self, url, headers, body, timeout):
        self.bodies.append(body)
        r = self.replies.pop(0)
        if isinstance(r, tuple):
            return r
        return 200, {"candidates": [{"content": {"parts": [{"text": r}]}}]}

    def client(self):
        return GeminiClient("KEY", models=("m1",), transport=self, sleep=lambda s: None, retries_per_model=0)

    @property
    def last_prompt(self):
        return self.bodies[-1]["contents"][0]["parts"][0]["text"]

    @property
    def last_system(self):
        return self.bodies[-1]["systemInstruction"]["parts"][0]["text"]


# ------------------------------------------------------------------ context
def test_context_contains_alerts_visits_and_log(agent):
    c = build_context(agent)
    assert "Blue Ford F150: first 07:55, last 13:11, 2 visit(s)" in c
    assert "17:40 [CRITICAL] Smoke detected at warehouse" in c
    assert "Blue Ford F150 parked at garage, 12:00." in c


def test_context_collapses_repeated_frames_and_stays_small(agent):
    c = build_context(agent)
    assert c.count("Blue Ford F150 parked at garage") < 12
    assert len(c) < 12000


def test_context_for_empty_agent():
    assert build_context(DroneAnalystAgent()) == "No frames have been processed."


# ------------------------------------------------------------------ answers
def test_gemini_answer_used_when_available(agent):
    spy = Spy("The truck entered twice (07:55 and 11:55).")
    a = answer(agent, spy.client(), "How many times did the truck enter?")
    assert a.engine == "gemini" and "twice" in a.text and "grounded" in a.note


def test_prompt_is_grounded_and_includes_exact_index_lookup(agent):
    spy = Spy("ok")
    answer(agent, spy.client(), "How many times did the truck enter?")
    assert "ONLY the log" in spy.last_system
    assert "entered 2 times today" in spy.last_prompt            # deterministic evidence is passed along
    assert "QUESTION: How many times did the truck enter?" in spy.last_prompt


def test_unmatched_question_marks_lookup_as_no_direct_match(agent):
    spy = Spy("ok")
    answer(agent, spy.client(), "zzzz qqqq")
    assert "(no direct match)" in spy.last_prompt


def test_503_falls_back_to_index_and_explains_honestly(agent):
    spy = Spy((503, {"error": {"message": "high demand", "status": "UNAVAILABLE"}}))
    a = answer(agent, spy.client(), "How many times did the truck enter?")
    assert a.engine == "index" and "2 times" in a.text
    assert "unavailable" in a.note.lower() and "server busy" in a.note and "key" not in a.note.lower()


def test_no_key_answers_from_index(agent):
    a = answer(agent, None, "show all truck events")
    assert a.engine == "index" and "Blue Ford F150" in a.text and "no Gemini key" in a.note


# ------------------------------------------------------------------ summary
def test_summary_uses_gemini_when_available(agent):
    spy = Spy("A hooded person loitered at the gate at midnight and smoke appeared at the warehouse at 17:40.")
    s = one_sentence_summary(agent, spy.client())
    assert s.engine == "gemini" and "smoke" in s.text
    assert "exactly one sentence" in spy.last_system


def test_summary_falls_back_to_rule_based(agent):
    s = one_sentence_summary(agent, None)
    assert s.engine == "index" and "213 frames" in s.text


def test_summary_of_empty_agent():
    assert one_sentence_summary(DroneAnalystAgent(), None).text == "No frames processed yet."
