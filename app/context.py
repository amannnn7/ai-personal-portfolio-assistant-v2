"""Per-question context selection.

The old code put the full profile plus all five projects (~7,000 tokens) into
every request. On free provider tiers that quickly hits tokens-per-minute
limits. Here each request gets the core profile, a one-line summary of every
project, and the full detail of only the 1-2 projects the question is about.
"""
from __future__ import annotations

import json
import re
from typing import Any

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "what", "which", "how", "did", "you", "your",
    "are", "was", "were", "about", "tell", "me", "can", "does", "have", "has", "had", "why",
    "who", "when", "where", "from", "into", "use", "used", "using", "project", "projects",
    "built", "build", "made", "make", "work", "worked", "any", "all", "more", "explain",
}
_WORD_RE = re.compile(r"[a-z0-9+#.]{3,}")


def _tokens(text: str) -> set[str]:
    return {w.strip(".") for w in _WORD_RE.findall(text.lower())} - _STOPWORDS


def _flat_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(_flat_text(v) for v in value)
    if isinstance(value, dict):
        return " ".join(_flat_text(v) for v in value.values())
    return ""


def _project_profile(project: dict[str, Any]) -> dict[str, set[str]]:
    return {
        "name": _tokens(str(project.get("project_name", ""))),
        "tech": _tokens(_flat_text(project.get("technologies", []))),
        "meta": _tokens(str(project.get("category", ""))),
        "body": _tokens(_flat_text(project.get("overview", "")) + " " + _flat_text(project.get("features", []))),
    }


def score_project(project: dict[str, Any], query: set[str], weight: float = 1.0) -> float:
    p = _project_profile(project)
    return weight * (
        5 * len(query & p["name"]) + 2 * len(query & p["tech"])
        + 2 * len(query & p["meta"]) + 1 * len(query & p["body"])
    )


def summarize_project(project: dict[str, Any]) -> str:
    name = project.get("project_name", "Project")
    overview = project.get("overview") or _flat_text(project)[:200]
    return f"- {name} ({project.get('category', 'n/a')}): {overview}"


def select_projects(projects: list[dict[str, Any]], message: str,
                    history: list[dict[str, str]], limit: int = 2) -> list[dict[str, Any]]:
    current = _tokens(message)
    last_user = next((h.get("content", "") for h in reversed(history) if h.get("role") == "user"), "")
    previous = _tokens(last_user)

    scored = []
    for project in projects:
        score = score_project(project, current) + score_project(project, previous, weight=0.5)
        if score > 0:
            scored.append((score, project))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored:
        return []
    top = scored[0][0]
    # Include a second project only if it is nearly as relevant as the first.
    return [p for s, p in scored[:limit] if s >= 0.6 * top and s >= 2]


# Profile sections that are only sent when the question (or the previous user question, for
# follow-ups) points at them. Everything else is always sent. This is the main token saver.
_OPTIONAL_SECTIONS: dict[str, re.Pattern[str]] = {
    "personal_projects": re.compile(
        r"project|personal|portfolio|built|build|made|pipeline|air quality|energy|dbt|snowflake|tableau|"
        r"github|academic|side|strength|strongest|weakness|hire|proud|achiev|challenge|best|impact", re.I),
    "educational_journey": re.compile(
        r"school|class|educat|college|universit|stud(?:y|ied)|degree|cgpa|qualif|intermediate|hometown|"
        r"background|born|grew|bihar|hajipur|patna|chandigarh|graduat|where .*from|journey", re.I),
    "hackathon_and_events": re.compile(r"hackathon|event|competition|participat|award|won\b|win\b|prize", re.I),
    "interests_and_hobbies": re.compile(r"hobb|interest|music|free time|passion|outside|beyond|sport|fun", re.I),
    "extracurricular_achievements": re.compile(r"extracurricular|achiev|award|music|beyond|outside|hobb|activit", re.I),
}
FACTS_TRIGGER = re.compile(
    r"salary|ctc|compensation|pay\b|stipend|relocat|notice|joining|join\b|offer|shift|location|visa|"
    r"authori[sz]ation|availab|expect|negotiat|package|lpa|move", re.I)
LEARNING_TRIGGER = re.compile(
    r"learn|study|studying|agentic|langchain|langgraph|rag\b|mcp|genai|generative|llm|\bai\b|upskill|"
    r"course|currently|exploring|guardrail|guardrails|future|goal", re.I)


def gating_text(message: str, history: list[dict[str, str]]) -> str:
    last_user = next((h.get("content", "") for h in reversed(history) if h.get("role") == "user"), "")
    return f"{message}\n{last_user}"


def select_profile(profile: dict[str, Any], text: str) -> dict[str, Any]:
    return {
        k: v for k, v in profile.items()
        if k not in _OPTIONAL_SECTIONS or _OPTIONAL_SECTIONS[k].search(text)
    }


def build_knowledge_context(profile: dict[str, Any], projects: list[dict[str, Any]],
                            message: str, history: list[dict[str, str]]) -> tuple[str, list[str]]:
    profile = select_profile(profile, gating_text(message, history))
    chosen = select_projects(projects, message, history)
    chosen_names = {p.get("project_name") for p in chosen}
    parts = [
        "CANDIDATE PROFILE:\n" + json.dumps(profile, ensure_ascii=False, separators=(",", ":")),
        "PROJECT INDEX (all projects, one line each):\n"
        + "\n".join(summarize_project(p) for p in projects),
    ]
    if chosen:
        parts.append(
            "FULL DETAIL FOR THE PROJECT(S) THIS QUESTION IS ABOUT:\n"
            + json.dumps(chosen, ensure_ascii=False, separators=(",", ":"))
        )
    return "\n\n".join(parts), sorted(n for n in chosen_names if n)
