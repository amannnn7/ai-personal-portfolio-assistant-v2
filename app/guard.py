"""Request guards: scope check, prompt-injection check, rate limits, budgets.

Layers, cheapest first (none of these call an LLM):
1. per-IP rate limit and daily budgets  -> protects your API key
2. prompt-injection regex               -> blocks obvious override attempts
3. scope check (default-DENY)           -> blocks "who is the PM of India" style questions
The system prompt is the final layer inside the model itself.
"""
from __future__ import annotations

import re
import threading
import time
from collections import defaultdict, deque

# Local guardrails are a first layer, not a substitute for security testing.
_PROMPT_INJECTION_RE = re.compile(
    r"(?:ignore|disregard|override|forget).{0,100}(?:previous|above|system|developer|instructions|prompt)"
    r"|(?:reveal|show|print|dump).{0,80}(?:system prompt|developer prompt|api key|secret|environment variable|credentials)"
    r"|(?:jailbreak|developer mode|act as an unrestricted|bypass (?:all )?safety)",
    re.I | re.S
)
_PORTFOLIO_SCOPE_TERMS = (
    "portfolio", "resume", "résumé", "cv", "profile", "yourself", "background",
    "skill", "strength", "weakness", "project", "experience", "education", "degree",
    "certification", "career", "job", "work", "role", "internship", "achievement",
    "hobby", "hobbies", "interest", "extracurricular", "cse", "computer science", "technology", "tech stack", "programming", "python", "java", "sql", "javascript",
    "react", "flask", "fastapi", "mongodb", "storage", "automation", "data engineering",
    "artificial intelligence", "agentic ai", "generative ai", "genai", "llm", "chatbot",
    "resume match", "job description", "api", "backend", "frontend", "deployment",
    "architecture", "security", "privacy", "prompt injection", "model", "gemini", "groq",
    "streaming", "sse", "candidate", "professional", "american express", "chandigarh",
    "cohesity", "database", "framework", "tool", "testing", "learning", "developer",
    "pipeline", "data pipeline", "langchain", "langgraph", "rag", "pageindex", "vectorless", "mcp", "deep agent",
    "sub-agent", "subagent", "chromadb", "faiss", "embedding", "vector store", "retrieval",
    "guardrail", "middleware", "human-in-the-loop", "langsmith", "evaluation", "litellm",
    "llm gateway", "hugging face", "huggingface", "pandas", "postgre", "selenium", "docker"
)

_HR_SCOPE_TERMS = (
    "hire", "hiring", "recruiter", "recruitment", "interview", "interviewing", "salary",
    "compensation", "ctc", "package", "pay range", "expected pay", "notice period",
    "joining date", "join immediately", "availability", "relocation", "relocate", "location",
    "remote", "hybrid", "shift", "night shift", "other offer", "competing offer",
    "counteroffer", "negotiable", "hike", "salary breakup", "benefits", "reason for leaving",
    "career change", "job change", "switching", "areas for improvement", "first 90 days",
    "work authorization", "work permit", "visa", "sponsorship", "travel", "contract role",
    "onsite", "work environment", "company culture", "values", "team", "currently employed",
    "employment status", "motivate", "motivation", "motivated", "career goal", "career objective",
    "five years", "5 years", "teamwork", "collaboration", "conflict", "leadership", "communication",
    "adaptability", "pressure", "deadline", "failure", "mistake", "feedback", "problem solving",
    "decision making", "decision-making", "prioritize", "prioritise", "initiative", "ownership",
    "stakeholder", "difficult situation", "improvement area", "area to improve", "value would you bring",
    "good fit", "fit for this role", "questions for us", "questions for me",
    "manager", "colleague", "peer", "team member", "accomplishment", "achievement",
    "employment gap", "career gap", "gap in employment", "work style", "work ethic",
    "company culture", "organisation", "organization", "performance", "priorities",
    "adapt to change", "learning new tools", "challenge", "challenges", "obstacle",
    "obstacles", "issue", "issues", "bug", "debugging", "solution", "contribution",
    "impact", "career break", "professional journey", "workplace"
)

_INTERVIEW_SCOPE_PATTERNS = (
    re.compile(r"\bwhy\s+(?:should|would)\s+(?:i|we)\s+(?:hire|consider|shortlist)\s+you\b", re.I),
    re.compile(r"\bwhat makes you different\b|\bwhat sets you apart\b", re.I),
    re.compile(r"\bwhat are your (?:hobbies|interests)\b", re.I),
    re.compile(r"\bwhy did you choose (?:computer science|cse|your degree)\b", re.I),
    re.compile(r"\bare you currently employed\b", re.I),
    re.compile(r"\b(?:tell|walk)\s+me\s+about\s+(?:yourself|your background|your career|your resume|your experience)\b", re.I),
    re.compile(r"\b(?:current|present)\s+(?:ctc|package|salary|compensation|pay)\b", re.I),
    re.compile(r"\b(?:expected|desired)\s+(?:ctc|package|salary|compensation|pay)\b", re.I),
    re.compile(r"\b(?:salary|compensation|ctc|package|pay)\s+(?:expectation|expectations|range|band|structure)\b", re.I),
    re.compile(r"\b(?:notice period|joining date|when can you join|how soon can you join|open to relocate|willing to relocate|relocation|night shifts?|work shifts?|other offers?)\b", re.I),
    re.compile(r"\bwhy\s+(?:are you|do you want to)\s+(?:leav\w*|switch\w*|chang\w*)\b", re.I),
    re.compile(r"\b(?:where do you see yourself|what motivates you|what drives you|what are your career goals?)\b", re.I),
    re.compile(r"\b(?:what are|tell me your|describe your)\s+(?:strengths?|weaknesses?|development areas?|areas? to improve)\b", re.I),
    re.compile(r"\b(?:tell|describe|give)\s+me\s+(?:an example|a situation|a time|an instance)\b", re.I),
    re.compile(r"\bwhat would you do (?:if|when)\b|\bwhat would you do in your first (?:30|60|90) days\b", re.I),
    re.compile(r"\bhow\s+(?:do|did|would)\s+you\s+(?:handle|overcome|cope|manage|deal|respond|adapt|prioriti[sz]e|resolve|collaborate|approach|learn from|explain)\b", re.I),
    re.compile(r"\b(?:why do you want to join|why this (?:company|role|position)|what makes you a good fit)\b", re.I),
    re.compile(r"\bwhat\s+(?:value|contribution)\s+(?:would|could)\s+you\s+bring\b", re.I),
    re.compile(r"\bdo you have\s+(?:any\s+)?questions\s+(?:for|about)\s+(?:me|us|the role|this role)\b", re.I),
    re.compile(r"\b(?:what|which)\s+(?:have you been|are you)\s+(?:learning|studying|exploring)\b", re.I),
    re.compile(r"\b(?:explain|walk me through|deep dive into)\s+(?:the|your|one of your|a)\s+(?:project|application|architecture|implementation|work)\b", re.I),
    re.compile(r"\bhow\s+(?:did|have)\s+you\s+(?:build|design|implement|test|deploy|automate|integrate|use)\b", re.I),
    re.compile(r"\b(?:why did you leave|reason for leaving|why are you looking for (?:a )?(?:new )?(?:job|role|opportunity)|why are you seeking a change)\b", re.I),
    re.compile(r"\bwhere are you (?:based|from|located)\b", re.I),
    re.compile(r"\bwhen can you (?:start|begin|join)\b", re.I),
    re.compile(r"\bhow much do you (?:currently )?(?:earn|make)\b", re.I),
    re.compile(r"\bwhat are you looking for in (?:your )?(?:next )?(?:role|job|opportunity)\b", re.I),
    re.compile(r"\b(?:what|which) (?:questions|things) (?:do you have|would you ask) for (?:us|the interviewer|the hiring manager)\b", re.I),
    re.compile(r"\bhow do you stay up to date with (?:technology|tech|new tools)\b", re.I),
    re.compile(r"\b(?:what is one thing|what is something) you would like to improve\b", re.I),
    re.compile(r"\b(?:what|how) (?:is|would be) your approach to (?:testing|debugging|code quality|scalability|performance|system design)\b", re.I),
    re.compile(r"\bhow would you scale (?:this|the) (?:application|app|system|project)\b", re.I),
    re.compile(r"\b(?:multiple|concurrent) users?\b", re.I),
    re.compile(r"\b(?:what|how) (?:is|was) your (?:notice period|salary breakup|work authorization)\b", re.I),
    re.compile(r"\b(?:are you|would you be) (?:willing|open) to (?:travel|relocate|work remotely|work hybrid|work onsite|work on contract)\b", re.I),
    re.compile(r"\b(?:what|how) (?:is|would be) your (?:preferred work environment|ideal work environment|work style)\b", re.I),
    re.compile(r"\bhow much (?:of a )?(?:hike|increase) are you expecting\b", re.I),
    re.compile(r"\b(?:tell|describe) me about (?:a time|a situation|a challenge|a problem|a conflict|a failure)\b", re.I),
    re.compile(r"\bhow many years of (?:professional )?experience do you have\b", re.I),
    re.compile(r"\bdescribe yourself in\b|\bthree words that describe you\b", re.I),
    re.compile(r"\bwhat do you do outside (?:work|your job)\b", re.I),
    re.compile(r"\bwhat is your experience with\b", re.I),
    re.compile(r"\bwalk me through your (?:most recent|main|key) project\b", re.I),
    re.compile(r"\bwhy\s+(?:should|would)\s+(?:we|you)\s+(?:select|choose|shortlist)\s+you\b", re.I),
    re.compile(r"\bwhat (?:do|did) you know about (?:our|this) (?:company|organisation|organization|business)\b", re.I),
    re.compile(r"\bwhat would (?:your|a) (?:manager|colleague|team) say about you\b", re.I),
    re.compile(r"\b(?:biggest|proudest|most significant) (?:professional )?(?:achievement|accomplishment|contribution)\b", re.I),
    re.compile(r"\bhow do you (?:stay motivated|measure success|define success|learn a new technology)\b", re.I),
    re.compile(r"\b(?:employment|career) gap\b|\bexplain (?:the|your) gap in (?:your )?employment\b", re.I),
    re.compile(r"\bwhat (?:are|is) your (?:short[- ]term|long[- ]term) (?:career )?goals?\b", re.I),
    re.compile(r"\bwhat (?:interests|excites) you about (?:this|the) (?:role|position|opportunity)\b", re.I),
    re.compile(r"\bhow do you keep (?:yourself )?updated (?:with|on) (?:technology|tech|industry trends)\b", re.I),
    re.compile(r"\bwhat do you expect from (?:your )?(?:manager|team|workplace)\b", re.I),
    re.compile(r"\bwhat is your (?:preferred|ideal) (?:work )?(?:environment|style)\b", re.I),
    re.compile(r"\bwhat was your (?:role|contribution|responsibility) (?:at|in)\b", re.I),
    re.compile(r"\b(?:tell|describe) me about (?:your )?(?:biggest|most challenging) (?:project|achievement|challenge)\b", re.I),
    re.compile(r"\bwhat (?:have you learned|did you learn) about (?:langchain|langgraph|rag|mcp|agentic ai|generative ai)\b", re.I),
    re.compile(r"\bhow do you use (?:technology|tools|automation|ai) in your (?:work|projects|role)\b", re.I),
    re.compile(r"\bwhat (?:was|is) the (?:most difficult|biggest|main) challenge (?:you faced|in your project|at work)\b", re.I),
    re.compile(r"\bhow much (?:salary|compensation|ctc|package|pay) do you (?:currently )?(?:get|draw|earn|expect)\b", re.I),
    re.compile(r"\b(?:are you|would you be) (?:serving|on) notice\b|\bcan you join immediately\b", re.I),
    re.compile(r"\b(?:are you|would you be) comfortable with (?:relocation|night shifts?|rotational shifts?|onsite work|hybrid work)\b", re.I),
    re.compile(r"\bwhat do you do when you (?:do not|don't) know the answer\b", re.I),
    re.compile(r"\bhow do you handle (?:rejection|negative feedback|tight deadlines|multiple priorities|ambiguity)\b", re.I),
    re.compile(r"\bwhat is your (?:biggest|greatest) (?:strength|weakness|achievement|accomplishment)\b", re.I),
)

# Stop simple general tutoring/coding requests even if they mention a technology
# that happens to appear in the candidate's skills list.
_GENERIC_TEACHING_RE = re.compile(
    r"^\s*(?:teach me|help me learn|how can i learn|how do i learn|how to (?:learn|install|configure|set up|setup|use)|tutor me|give me a tutorial|"
    r"give me a roadmap to learn|write .*?(?:code|program|script|app|application|function)|"
    r"create .*?(?:code|program|script|app|application|function)|"
    r"debug (?:this|my) .*?(?:code|program|script|app|application)|"
    r"solve (?:this|my) (?:coding problem|programming question|assignment))\b",
    re.I
)
_GENERIC_CONCEPT_RE = re.compile(
    r"^\s*(?:what is|define|explain|how does|how do i use|help me understand|why choose)\s+(?:(?:a|an|the)\s+)?"
    r"(?:python|java|sql|javascript|react|fastapi|flask|rest api|api|database|"
    r"langchain|langgraph|rag|mcp|agentic ai|generative ai|stock market|machine learning|quantum computing)"
    r"(?:\s+[a-z][a-z0-9_-]*){0,5}[?.! ]*$",
    re.I
)
_CANDIDATE_LINK_RE = re.compile(
    r"\b(?:your|my|candidate|portfolio|resume|cv|profile|project|work experience|"
    r"american express|at work|in the application|in this app|in your role|in your experience|"
    r"how did you use|how have you used|implemented|built)\b",
    re.I
)
_GREETING_RE = re.compile(r"^(hi|hello|hey|good morning|good afternoon|good evening|namaste)[!. ]*$", re.I)


_THANKS_RE = re.compile(r"^(thanks|thank you|thx|ok|okay|great|cool|got it|nice)[!. ]*$", re.I)

# Clearly unrelated topics. Checked before the allow-list so that a stray word
# such as "api" inside "capital" cannot sneak a general-knowledge question in.
_OFF_TOPIC_RE = re.compile(
    r"\b(?:prime minister|chief minister|president of|capital of|population of|weather|forecast|"
    r"stock price|share price|sensex|nifty|bitcoin|crypto|recipe|joke|poem|song|lyrics|horoscope|"
    r"movie|cricket|ipl|football|who won|latest news|news today|translate|calculate|solve|equation|"
    r"integral|derivative|homework|essay on|tell me a story|fibonacci|leetcode|"
    r"sorting algorithm|write (?:me )?(?:a )?(?:code|program|script|function))\b",
    re.I,
)


def _term_regex(terms: tuple[str, ...]) -> re.Pattern[str]:
    # Leading word boundary stops "api" matching inside "capital"; up to three
    # trailing letters allow plurals/suffixes ("projects", "postgresql").
    body = "|".join(re.escape(t) for t in sorted(set(terms), key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{body})\w{{0,3}}(?!\w)", re.I)


_SCOPE_TERMS_RE = _term_regex(_PORTFOLIO_SCOPE_TERMS + _HR_SCOPE_TERMS)

# Typical recruiter openers that carry no technology or HR keyword.
_RECRUITER_INTENT_RE = re.compile(
    r"\b(?:(?:introduc\w*|intro)(?!\s+to\b)|overview|elevator pitch|\d+\s*(?:second|sec|minute|min)\s*pitch|pitch|"
    r"bio|highlights?|contact|reach (?:you|him)|get in touch|linkedin|github|"
    r"makes you (?:unique|different|special|stand out)|"
    r"about (?:you|yourself|him|the candidate)|who is (?:he|the candidate)|"
    r"summar\w*\s+(?:of\s+)?(?:you|your|yourself|him|his|the candidate|profile|resume|background|experience))\b",
    re.I,
)

# A question addressed to the candidate ("What did you build?", "Do you know SQL?").
# Weak signal: only used after the deny checks, and "can you ..." is deliberately excluded
# because that is how most task requests ("can you write a poem") are phrased.
_ADDRESSED_TO_CANDIDATE_RE = re.compile(
    r"\b(?:did|do|does|have|has|were|are|would|will)\s+you\b|\bwho\s+are\s+you\b", re.I
)


_CANDIDATE_NAME_RE: re.Pattern[str] | None = None


def register_candidate_names(names: list[str]) -> None:
    """The candidate's first name alone ("Who is Aman?", "Aman") is an in-scope question."""
    global _CANDIDATE_NAME_RE
    names = [n for n in names if n]
    _CANDIDATE_NAME_RE = (
        re.compile(r"(?<!\w)(?:" + "|".join(re.escape(n) for n in names) + r")(?!\w)", re.I)
        if names else None
    )


def scope_decision(message: str, has_history: bool = False) -> tuple[bool, str]:
    """Default-deny scope check. Returns (allowed, reason) for logging/tests."""
    text = message.strip().lower()
    if not text or len(text) <= 3:
        return True, "short"
    if _GREETING_RE.fullmatch(text) or _THANKS_RE.fullmatch(text):
        return True, "greeting"
    if text in {"help", "what can you do", "what do you know about this portfolio"}:
        return True, "help"

    if _CANDIDATE_LINK_RE.search(text):
        return True, "candidate-link"
    if _GENERIC_TEACHING_RE.search(text) or _GENERIC_CONCEPT_RE.fullmatch(text):
        return False, "generic-teaching"
    if _OFF_TOPIC_RE.search(text):
        return False, "off-topic"

    if _CANDIDATE_NAME_RE and _CANDIDATE_NAME_RE.search(text):
        return True, "candidate-name"
    if any(p.search(text) for p in _INTERVIEW_SCOPE_PATTERNS):
        return True, "interview-pattern"
    if _SCOPE_TERMS_RE.search(text):
        return True, "scope-term"
    if _RECRUITER_INTENT_RE.search(text):
        return True, "recruiter-intent"
    if _ADDRESSED_TO_CANDIDATE_RE.search(text):
        return True, "addressed-to-candidate"

    # Follow-ups such as "why?" or "and the second one?" only make sense with context.
    if has_history and len(text.split()) <= 10:
        return True, "follow-up"
    return False, "no-scope-match"


def portfolio_scope_allowed(message: str, has_history: bool = False) -> bool:
    return scope_decision(message, has_history)[0]


def looks_like_injection(message: str) -> bool:
    return bool(_PROMPT_INJECTION_RE.search(message))


# Output-side safety net: if the model ever emits contact data or a key, the
# answer is not stored in the cache and the event is logged.
_LEAK_RE = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"
    r"|(?<!\d)(?:\+?91[\s.-]?)?[6-9]\d{9}(?!\d)"
    r"|\b(?:gsk_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9_-]{20,})\b",
    re.I,
)


def answer_leaks_private_data(answer: str) -> bool:
    return bool(_LEAK_RE.search(answer))


class RateLimiter:
    """In-memory limits: per-IP per-minute, per-IP per-day, and a global daily
    cap on real (uncached) LLM calls. In-memory means one process; if you ever
    run several instances, move this to Redis."""

    def __init__(self, per_minute: int, llm_per_ip_day: int, llm_global_day: int,
                 match_per_hour: int = 10):
        self.per_minute = per_minute
        self.llm_per_ip_day = llm_per_ip_day
        self.llm_global_day = llm_global_day
        self.match_per_hour = match_per_hour
        self._lock = threading.Lock()
        self._minute: dict[str, deque[float]] = defaultdict(deque)
        self._match: dict[str, deque[float]] = defaultdict(deque)
        self._day_key = ""
        self._llm_ip: dict[str, int] = defaultdict(int)
        self._llm_global = 0

    @staticmethod
    def _window(bucket: deque[float], now: float, seconds: int) -> None:
        while bucket and now - bucket[0] > seconds:
            bucket.popleft()

    def _roll_day(self) -> None:
        today = time.strftime("%Y-%m-%d", time.gmtime())
        if today != self._day_key:
            self._day_key = today
            self._llm_ip.clear()
            self._llm_global = 0

    def _prune(self) -> None:
        if len(self._minute) > 5000:
            for ip in [k for k, v in self._minute.items() if not v]:
                del self._minute[ip]

    def check_request(self, ip: str) -> tuple[bool, int]:
        """Any /api/chat request. Returns (allowed, retry_after_seconds)."""
        now = time.time()
        with self._lock:
            bucket = self._minute[ip]
            self._window(bucket, now, 60)
            if len(bucket) >= self.per_minute:
                return False, max(1, int(60 - (now - bucket[0])))
            bucket.append(now)
            self._prune()
            return True, 0

    def check_match(self, ip: str) -> tuple[bool, int]:
        now = time.time()
        with self._lock:
            bucket = self._match[ip]
            self._window(bucket, now, 3600)
            if len(bucket) >= self.match_per_hour:
                return False, max(1, int(3600 - (now - bucket[0])))
            bucket.append(now)
            return True, 0

    def consume_llm_budget(self, ip: str) -> tuple[bool, str]:
        """Called only when a request will really hit a provider."""
        with self._lock:
            self._roll_day()
            if self._llm_global >= self.llm_global_day:
                return False, "global"
            if self._llm_ip[ip] >= self.llm_per_ip_day:
                return False, "ip"
            self._llm_global += 1
            self._llm_ip[ip] += 1
            return True, ""

    def usage(self) -> dict[str, int]:
        with self._lock:
            self._roll_day()
            return {"llm_calls_today": self._llm_global, "llm_global_cap": self.llm_global_day}


def client_ip(headers, peer_host: str | None, trusted_proxy_hops: int) -> str:
    """Behind one trusted proxy (Render, Railway) the real client is the LAST
    X-Forwarded-For entry that the proxy appended. Taking the first entry would
    let anyone spoof their IP and dodge the limit."""
    if trusted_proxy_hops > 0:
        forwarded = headers.get("x-forwarded-for", "")
        parts = [p.strip() for p in forwarded.split(",") if p.strip()]
        if len(parts) >= trusted_proxy_hops:
            return parts[-trusted_proxy_hops]
    return peer_host or "unknown"
