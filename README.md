# Personal AI Portfolio Assistant

A recruiter-facing AI application that lets visitors have a conversation with a candidate's professional profile. It includes streamed chat, conversation context, project knowledge files, and PDF/DOCX/TXT job-description matching.

The repository is designed as a reusable starter: replace the sample candidate profile and project JSON files with your own verified information.

## What it does

- Answers questions about education, experience, skills, projects, architecture, testing, challenges, and current project status.
- Streams answers token-by-token and automatically falls back to the next model in a chain when one is busy, slow or failing.
- Caches finished answers to repeated questions so they cost no API call.
- Protects the owner's API key with per-IP rate limits, daily budgets and a default-deny scope guard.
- Preserves recent conversation turns so follow-up questions have context.
- Loads candidate information from editable JSON files rather than hard-coding it in prompts.
- Accepts PDF, DOCX, and TXT job descriptions (up to 5 MB) and returns an evidence-based match assessment.
- Includes responsive UI, dark mode, suggested questions, stop-generation control, and health status.

## Architecture

```text
Browser (HTML/CSS/JavaScript)
       | same-origin Fetch + SSE
       v
FastAPI application
       |-- candidate_profile.json
       |-- projects/*.json
       |-- Groq Chat Completions (streaming)
       |-- PDF/DOCX/TXT text extraction
       `-- LLM-based job-description assessment
```

## Project structure

```text
ai_personal_portfolio_assistant/
├── app/
│   ├── main.py
│   ├── candidate_profile.json
│   └── projects/
│       ├── 01_*.json
│       └── ...
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── tests/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Run locally (Windows PowerShell)

1. Install Python 3.10 or newer.
2. Open PowerShell in the project directory.
3. Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

5. Create your environment file:

```powershell
Copy-Item .env.example .env
```

6. Add your Groq API key to `.env`. Never commit `.env` or paste the key into frontend code.
7. Start the application:

```powershell
uvicorn app.main:app --reload
```

8. Open http://127.0.0.1:8000

Interactive API docs are disabled by default; set `ENABLE_DOCS=true` locally to use http://127.0.0.1:8000/docs.

## Customize it for another person

### 1. Candidate profile

Edit `app/candidate_profile.json`. Keep facts specific and verifiable. Separate:
- professional experience
- personal projects
- academic projects
- certifications
- skills and education

### 2. Project knowledge

Add one JSON file per project under `app/projects/`. Suggested fields:
- `project_name`, `category`, `overview`, `problem_statement`
- `technologies`, `architecture`, `features`
- `my_contribution` or `key_contributions`
- `challenges`, `testing`, `results`
- `deployment_status`, `limitations`, `status`

The sample files intentionally retain uncertainty where deployment or rollout is not confirmed. Do not replace this with stronger claims unless you can verify them.

### 3. Model

Set `GROQ_MODEL` in `.env` to a model currently available to your Groq account. Model availability and free-tier limits can change.

## Job-description matching

Use the upload panel to provide a PDF, DOCX, or TXT job description. The backend extracts text and asks the LLM for:
- match percentage
- strong matches
- partial matches
- gaps
- questions to verify
- a cautious recommendation

This is an AI-assisted estimate, not a deterministic ATS score, hiring decision, or guarantee. Scanned PDFs without an extractable text layer may not work. Review the output before sharing it.

## Deployment

This version serves the frontend and API from one FastAPI service, simplifying deployment to a Python-capable host.

Typical deployment steps:
1. Push the repository to GitHub (do not include `.env`).
2. Create a Python web service on a host such as Render or Railway.
3. Set build/install command to `pip install -r requirements.txt`.
4. Set start command to `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
5. Add `GROQ_API_KEY` and `GROQ_MODEL` as host environment variables.
6. Open the deployed URL and test `/api/health`, chat, and JD upload.

The frontend is served by FastAPI at `/`, so a separate Vercel frontend is not required for this starter. If you later split frontend and backend, configure a strict `CORS_ORIGINS` allowlist and update the frontend API base URL.

## Before making it public

- Replace all sample profile and project information with facts you are comfortable publishing.
- Remove internal hostnames, customer data, IP addresses, screenshots, credentials, tickets, and proprietary implementation details.
- Confirm you have permission to describe employer work publicly. Keep descriptions high-level where required by company policy.
- Use a dedicated API key with usage limits where available; monitor usage and rotate the key if exposed.
- Add rate limiting, abuse protection, logging policy, and authentication for any non-demo or high-traffic deployment.
- Consider privacy and retention rules before allowing visitors to upload documents. This starter processes uploaded files in memory and does not intentionally save them to disk.
- The sample profile is a starting dataset, not a claim that every detail is independently verified.

## Current limitations / next engineering improvements

- Conversation history is held in browser memory and resets on refresh; it is not a persistent user account or database.
- The LLM's match percentage is a model estimate, not a mathematically calibrated score.
- No vector database or retrieval-augmented generation (RAG) is included; the current candidate/project JSON knowledge base is passed directly in the prompt.
- No authentication, rate limiting, analytics, or multi-tenant candidate management is included.
- Add automated API tests, structured logs, deployment health checks, and a configurable candidate-data validation layer before production use.

## Suggested next AI engineering milestones

1. Add automated tests for profile loading, file parsing, streaming, and JD matching.
2. Add deterministic skill extraction and weighted matching alongside the LLM's explanation.
3. Add RAG when the knowledge base becomes too large for a single prompt.
4. Add conversation persistence with explicit privacy and retention controls.
5. Add evaluation datasets to test hallucination resistance and answer quality.
6. Add Docker and CI/CD deployment workflows.

## License

Choose a license before publishing this repository. If you intend others to reuse the starter, consider an open-source license and review its terms.


## Reliability and cost control

Request flow, cheapest check first: origin -> per-IP rate limit -> prompt-injection check -> scope check -> answer cache -> daily budget -> model chain.

- **Fallback chain** (`app/llm_router.py`): models are tried in order. A model that returns 429/5xx, rejects the request as too large, returns nothing, or hangs past `CHAT_FIRST_TOKEN_TIMEOUT` is skipped and put on a short cooldown so the next visitor is not delayed. Switching is only possible before the first token is shown; a failure mid-answer is reported, not hidden.
- **Answer cache** (`app/cache.py`): standalone questions are stored by normalized text plus a fingerprint of the profile, projects and prompts. Editing your data invalidates old answers automatically. Follow-up questions are never cached because they depend on the conversation.
- **Smaller prompts** (`app/context.py`): each request carries the core profile, a one-line index of all projects, and full detail only for the project(s) the question is about.
- **Private facts**: salary ranges and similar logistics live in the `INTERVIEW_FACTS` environment variable (or the git-ignored `app/private/interview_facts.txt`), never in the repository.
- **Limits**: `CHAT_RATE_PER_MINUTE`, `CHAT_LLM_PER_IP_DAY`, `CHAT_LLM_GLOBAL_DAY`. Counters are in memory (single process).

Run the tests with `python -m pytest tests/test_api.py`. They use fake providers and make no API calls.
