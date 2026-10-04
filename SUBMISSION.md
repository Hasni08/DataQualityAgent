# SUBMISSION.md — Assignment 1: Agent Arena (Agentic AI, Fall 2026)

> Fill in every placeholder below before submitting. The same details must
> appear in the separate `i<rollno>_submission.pdf` (with clickable links).

---

**Full name:** Your full name
**Roll number:** i221234 *(replace with your own roll number everywhere)*
**Class / section:** Your section
**University email:** Your university email
**GitHub username:** Your username
**Agent name:** Data Quality Investigation Agent
**Domain:** Data Quality Investigation — CSV diagnostics (proposed domain; read-only diagnostic tools)

**GitHub repository URL:** https://github.com/USER/REPOSITORY
**Final commit hash:** `<full commit hash from git rev-parse HEAD>`
**Working agent interface:** https://YOUR-APP.onrender.com/
**Health endpoint (GET):** https://YOUR-APP.onrender.com/health
**Arena endpoint (POST):** https://YOUR-APP.onrender.com/arena/run
**Manifest endpoint (GET):** https://YOUR-APP.onrender.com/arena/manifest
**API documentation:** https://YOUR-APP.onrender.com/docs

**Hosting provider:** Render (free web service; `render.yaml` included)
**Default model / provider:** `openai/gpt-oss-20b` via Groq (OpenAI-compatible chat-completions, JSON mode)
**Other available models:** `openai/gpt-oss-120b` (selectable in the UI / `model` field of `/arena/run`)

**Example input:**

```json
POST /arena/run
{
  "task": "Investigate this dataset for quality issues and give me a report.",
  "external_context": [],
  "arena_config": { "max_steps": 6, "fault": "none" },
  "dataset_id": "missing_values"
}
```

(Or in the UI: choose the `missing_values` sample dataset and press
RUN INVESTIGATION.)

**Expected result:** the agent profiles the dataset, observes missing cells,
chooses `check_missing_values`, then continues with further diagnostics it
deems relevant (duplicates/schema/outliers), and stops `completed` with a
structured report whose findings mention the missing values per column with
severity and recommendations.

**Cold-start / restart limitations:** free-tier hosting sleeps when idle and
uses ephemeral storage. Conversation sessions and uploaded datasets are held
in memory (single worker) and are lost on restart/wake; a page refresh plus a
new investigation always works. First request after a sleep may take ~30–60 s.

**Repository access:** instructor invited as collaborator (state: pending / accepted) — GitHub username announced in the Google Classroom assignment post.

**Public test results:** `evaluation/results/public_tests_results_*.json`
(produced by `python evaluation/run_public_tests.py --base-url <live-url>`;
model-comparison evidence: `evaluation/results/model_comparison_*.csv|.json|_summary.md`
produced by `--compare` with a real `GROQ_API_KEY`).

**Multi-turn clarification evidence:** start a chat without a dataset — the
agent replies with a clarification (`needs_clarification`); uploading the
dataset and replying in the same session continues the original goal and
completes the investigation (unit-tested in `tests/test_agent.py`).

---

## Submission checklist

- [ ] ZIP named `i<rollno>.zip` containing one top-level folder `i<rollno>/` with this project
- [ ] PDF named `i<rollno>_submission.pdf` uploaded separately (clickable links)
- [ ] `.env` (real keys) NOT included; only `.env.example` with blanks
- [ ] Final commit pushed; hash recorded above and unchanged in deployment
- [ ] `GET /health`, `GET /arena/manifest` verified publicly; `POST /arena/run` verified via `/docs` or HTTP client
- [ ] Instructor invited to the private repository
- [ ] Google Classroom shows **Turned in**
