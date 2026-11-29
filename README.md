# 🧭 PromptPilot
### An Intelligent Prompt Engineering and Optimization System Using Large Language Models
*BE Computer Science & Engineering (AI & ML) — academic project*

PromptPilot takes a basic prompt and analyses it with an explainable scorer. It generates improved versions using eight
prompt-engineering techniques and runs every version on a real LLM (Google Gemini, OpenAI or a local Ollama model). Each
response is evaluated on seven quality metrics, and the system recommends the best prompt and explains why. A research
module runs controlled experiments over a prompt dataset with repeated trials, stores everything in SQLite, and produces
statistics, hypothesis tests, interactive charts and an exportable report.

---

## Contents
1. [Problem statement](#problem-statement) · 2. [Objectives](#objectives) · 3. [Features](#features) · 4. [Architecture](#architecture)
5. [Technology stack](#technology-stack) · 6. [Installation (Windows)](#installation--windows-step-by-step) · 7. [API configuration](#api-configuration)
8. [How to run](#how-to-run) · 9. [Using the dashboard](#using-the-dashboard) · 10. [Conducting experiments](#conducting-experiments)
11. [Exporting results](#exporting-results) · 12. [Testing](#testing) · 13. [Troubleshooting](#troubleshooting) · 14. [Limitations](#limitations) · 15. [Future enhancements](#future-enhancements)

---

## Problem statement
LLM output quality depends strongly on how a prompt is written. Most users write short, ambiguous prompts and improve
them by trial and error. They do not know which prompting technique suits their task, and they have no systematic way to
compare results. PromptPilot automates prompt improvement and makes the comparison measurable and reproducible.

## Objectives
1. Develop an automated prompt optimization system.
2. Implement different prompt engineering strategies.
3. Evaluate prompt performance using a multi-dimensional evaluation framework.
4. Compare prompting strategies across task categories.
5. Identify the most effective prompting strategy for each task category.
6. Analyze the trade-off between output quality and response time.

## Features
| Area | What it does |
|---|---|
| **Prompt analysis** | Quality (0–100), ambiguity and specificity scores from 7 transparent checks; detected intent, task type, audience, constraints, expected output and missing context |
| **8 techniques** | Zero-shot · Role-based · Few-shot · Structured · Chain-of-thought-inspired · Context-enriched · Constraint-based · Automatic refinement (iterative, LLM-assisted with rule-based fallback) |
| **Real LLM execution** | Gemini, OpenAI, Ollama via REST, with retries, rate-limit and timeout handling, typed errors and token/latency tracking |
| **Evaluation** | 7 metrics (relevance, clarity, completeness, instruction following, specificity, structure, consistency), configurable weights, rule-based + LLM judge + hybrid, automatic fallback, labelled as estimates |
| **Recommendation** | Best prompt, improvement %, explanation of why it won, editing and re-running, iterative optimization (≤ 3 iterations) with diffs |
| **Comparison** | Side-by-side table, score cards, best highlighted, A-vs-B radar and metric deltas |
| **Experiments** | Dataset × techniques × trials (1–5), category filter, cost estimate, reproducibility snapshot, CSV/JSON export |
| **Analytics** | KPIs and 7 Plotly charts from stored data; mean/median/SD/95 % CI; paired t-test, Wilcoxon, Holm correction, Cohen's d_z; Kruskal–Wallis; H1–H4 verdicts; Markdown research report |
| **Library** | Save, edit, delete, search, filter, sort, copy and reuse prompts |
| **Demo mode** | Works offline with no key; simulated responses are clearly labelled and flagged in the database |
| **Security** | Keys only in `.env` or session memory; never stored in the database, logs or exports; secrets are redacted from error messages |

## Architecture
```mermaid
flowchart LR
    UI[Streamlit UI<br/>9 pages] --> X[Experiment engine]
    X --> A[Prompt analyzer] & O[Prompt optimizer] & L[LLM service] & E[Evaluator] & R[Recommender]
    L --> P[(Gemini / OpenAI / Ollama / Demo)]
    E --> L
    X --> DB[(SQLite)]
    UI --> AN[Analytics + report] --> DB
```
Full diagrams (system architecture, data flow, optimization flowchart, use case, sequence, ER) are in
[`docs/architecture.md`](docs/architecture.md). The methodology and evaluation framework are in [`docs/methodology.md`](docs/methodology.md).

## Technology stack
Python 3.10–3.13 · Streamlit · custom CSS · Plotly · SQLite · pandas · NumPy · scikit-learn (TF-IDF) · SciPy (statistics) ·
python-dotenv · requests (official REST APIs) · pytest

---

## Installation — Windows (step by step)
All commands are for **Windows PowerShell**.

**1. Install Python 3.11 or 3.12** from <https://www.python.org/downloads/windows/>. In the installer, tick **"Add python.exe to PATH"**. Check it:
```powershell
py --version
```

**2. Open the project folder**
```powershell
cd C:\Users\<you>\Downloads\PromptPilot
```

**3a. Automatic setup (recommended)** — creates the virtual environment, installs packages, creates `.env` and runs the tests:
```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

**3b. Manual setup**
```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```
> If `Activate.ps1` is blocked, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then try again.

**4. (Optional) Add your API key** — open `.env` in Notepad and set `GEMINI_API_KEY=...`. Leave it empty to use demo mode.
```powershell
notepad .env
```

## API configuration
| Variable | Purpose |
|---|---|
| `PROMPTPILOT_PROVIDER` | `demo`, `gemini`, `openai` or `ollama` (auto-detected if empty) |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Google Gemini. Get a key at <https://aistudio.google.com/apikey>. Default model `gemini-3.5-flash` |
| `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL` | OpenAI or any OpenAI-compatible server |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | Local Ollama (`ollama pull llama3.2`) |
| `PROMPTPILOT_TEMPERATURE`, `PROMPTPILOT_MAX_TOKENS`, `PROMPTPILOT_TIMEOUT` | Generation defaults |

You can also paste a key on the **Settings** page; it is kept only in memory for that browser session. Model names change
over time. Use **📃 Fetch my models** on the Settings page to list the models your key can access, or type a custom name.

## How to run
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```
or simply `.\run.ps1`. The app opens at <http://localhost:8501>. Stop it with **Ctrl + C**.

## Using the dashboard
The pages are Home · Prompt Optimizer · Prompt Comparison · Experiments · Dataset Management · Analytics · Prompt Library · Settings · About.

**Quick demo (2 minutes, no key):** Prompt Optimizer → load example *"Explain recursion"* → **Analyze** → **Optimize, generate & evaluate** →
read the recommendation → **Run iterative optimization** → **Save** → open **Prompt Comparison** → open **Analytics**.
See [`docs/user_guide.md`](docs/user_guide.md) for every screen.

## Conducting experiments
1. **Dataset Management:** use the built-in 36-prompt dataset or upload a CSV (`task_id, category, original_prompt, expected_output_or_reference`).
2. **Experiments:** pick the dataset, techniques and trials (≥ 2 measures consistency). Start with *Max prompts = 12* and check the API-call estimate.
3. **Run experiment.** Every run is stored as it completes, so interrupting does not lose data.
4. **Analytics:** turn off *Include demo runs*, select your experiment, and review the charts, statistics and hypothesis verdicts.
5. **Research report** tab → **Generate** → **Download (.md)**.

## Exporting results
* Experiments → Past experiments → **Export CSV / Export JSON** (the JSON includes the reproducibility configuration).
* Analytics → Statistics → export the filtered runs.
* Analytics → Research report → download Markdown.

## Testing
```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -v
```
The suite covers prompt analysis, optimization, evaluation and weighted scoring, judge parsing and fallback, the LLM
service (mocked HTTP: success, retries, rate limits, time-outs, invalid models, parameter fallbacks), database CRUD
and persistence, dataset validation, experiment execution, statistics and the report. `tests/test_app.py` drives
every page through Streamlit's official `AppTest` framework once Streamlit is installed. No test uses the network or a real key.

## Troubleshooting
| Problem | Fix |
|---|---|
| `py` / `python` not recognised | Reinstall Python with "Add to PATH" ticked, then open a new PowerShell window |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `streamlit` not recognised | Activate the venv first, or run `python -m streamlit run app.py` |
| "No API key configured" | Add the key to `.env` (then restart) or paste it in Settings, or switch to Demo mode |
| "API key was rejected" | Check the key and the project/billing in Google AI Studio |
| "Model not found" | Settings → **Fetch my models** and pick one from the list |
| "Rate limit or quota exceeded" | Wait a minute; use fewer prompts/trials or the *Rule-based* evaluator (halves the calls) |
| Ollama not reachable | Start Ollama (`ollama serve`) and check `OLLAMA_BASE_URL` |
| Port 8501 busy | `streamlit run app.py --server.port 8502` |
| Start with an empty database | Close the app and delete `data\promptpilot.db` |
| Excel shows odd characters in a CSV | Files are UTF-8 with BOM; open via Data → From Text/CSV if needed |

## Limitations
* Evaluation scores are automated **estimates** (heuristics and/or an LLM judge), not ground truth. LLM judges can be biased toward verbose or self-generated text.
* Findings apply only to the tested model, version, temperature and dataset.
* The rule-based analyzer and constraint parser use keywords and may miss unusual phrasing.
* The technique templates are generic rather than domain-tuned.
* Demo mode demonstrates the workflow only; its numbers must not be reported as results.
* It is a single-user local app: there is no authentication and no concurrent multi-user database.

## Future enhancements
* Human-evaluation module (blind A/B rating) to validate the automated scores.
* Embedding-based semantic similarity (e.g. sentence-transformers) for relevance and consistency.
* Beam search over prompt candidates (ProTeGi/OPRO-style) with a held-out validation set.
* Task-specific automatic graders (unit tests for code, exact match for QA, maths checkers).
* Multi-model comparison in one experiment; cost tracking per provider.
* Prompt versioning, team sharing and a REST API; deployment on Streamlit Community Cloud.

## Documentation
| File | Contents |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | 6 Mermaid diagrams, folder structure, design decisions |
| [`docs/methodology.md`](docs/methodology.md) | Research design, hypotheses, statistics, evaluation framework, module algorithms |
| [`docs/user_guide.md`](docs/user_guide.md) | Screen-by-screen guide, demo mode, sample experiment workflow |
| [`docs/project_report.md`](docs/project_report.md) | Abstract, literature review, methodology, results template, conclusion, future scope |
| [`docs/viva_questions.md`](docs/viva_questions.md) | Viva preparation questions and answers |

## References
See [`docs/project_report.md`](docs/project_report.md#references) for the full list with verified links.
