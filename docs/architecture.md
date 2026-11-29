# PromptPilot — System Architecture

All diagrams are written in **Mermaid**, so they are editable text. They render on GitHub, in VS Code (with the
"Markdown Preview Mermaid Support" extension) and at <https://mermaid.live>. Paste any block there to export a PNG/SVG for the report or PPT.

---

## 1. System architecture

```mermaid
flowchart TB
    subgraph UI["Presentation layer — Streamlit (app.py + views/)"]
        D[Home Dashboard] --- O[Prompt Optimizer] --- C[Prompt Comparison]
        E[Experiments] --- DS[Dataset Management] --- AN[Analytics]
        L[Prompt Library] --- S[Settings] --- AB[About]
    end

    subgraph CORE["Core services (core/)"]
        PA[prompt_analyzer.py<br/>explainable scoring]
        PO[prompt_optimizer.py<br/>8 techniques + refinement]
        PT[prompt_templates.py<br/>roles, examples, contexts]
        LS[llm_service.py<br/>Gemini · OpenAI · Ollama · Demo]
        EV[evaluation_engine.py<br/>rule-based + LLM judge]
        RE[recommendation_engine.py]
        EX[experiment_engine.py<br/>pipeline orchestration]
        AA[analytics.py<br/>statistics & hypotheses]
        RG[report_generator.py]
        DL[dataset_loader.py]
    end

    subgraph DATA["Data layer"]
        DB[(SQLite<br/>data/promptpilot.db)]
        CSV[/datasets/sample_prompts.csv/]
        ENV[/.env — API keys/]
    end

    subgraph EXT["External LLM providers"]
        G[Google Gemini API]
        OA[OpenAI API]
        OL[Ollama — local]
    end

    UI --> EX
    UI --> PA
    UI --> AA
    EX --> PO --> PT
    EX --> PA
    EX --> LS
    EX --> EV --> LS
    EX --> RE
    EX --> DB
    AA --> DB
    RG --> AA
    DL --> CSV
    LS --> G
    LS --> OA
    LS --> OL
    ENV -.-> LS
    U[utils/metrics.py<br/>TF-IDF · ROUGE-L · Flesch] --> EV
```

**Layering rule:** `core/` never imports Streamlit, so every algorithm can be unit-tested and reused from a script.

---

## 2. Data flow diagram (Level 1)

```mermaid
flowchart LR
    User((User)) -- prompt + preferences --> P1[1.0 Analyze prompt]
    P1 -- quality, ambiguity,<br/>weaknesses --> User
    P1 -- weaknesses --> P2[2.0 Generate optimized prompts]
    P2 -- 8 prompt variants --> P3[3.0 Execute on LLM]
    P3 <-- HTTPS REST --> LLM[(LLM provider)]
    P3 -- responses, latency, tokens --> P4[4.0 Evaluate responses]
    P4 -- judge request --> LLM
    P4 -- 7 metric scores + overall --> P5[5.0 Recommend best]
    P5 -- recommendation + explanation --> User
    P2 & P3 & P4 --> D1[(D1 SQLite: prompts,<br/>optimized_prompts,<br/>experiment_runs)]
    User -- CSV dataset --> P6[6.0 Validate & store dataset]
    P6 --> D2[(D2 SQLite: datasets,<br/>dataset_items)]
    D2 --> P7[7.0 Run experiment]
    P7 --> P2
    D1 --> P8[8.0 Analytics & report]
    P8 -- charts, statistics,<br/>CSV/JSON/MD exports --> User
    User -- save --> D3[(D3 SQLite: saved_prompts)]
```

---

## 3. Prompt optimization flowchart

```mermaid
flowchart TD
    A([1 · Receive original prompt]) --> B[2 · Analyze prompt<br/>7 rule-based checks]
    B --> C[3 · Identify weaknesses<br/>ambiguity · missing context ·<br/>no constraints · unclear format ·<br/>poor task definition]
    C --> D[4 · Generate optimized prompts<br/>Zero-shot · Role · Few-shot · Structured ·<br/>CoT-inspired · Context · Constraint · Auto-refine]
    D --> E[5 · Execute each prompt + original on selected LLM]
    E --> F[6 · Evaluate each response<br/>7 metrics, weighted overall]
    F --> G[7 · Compare scores]
    G --> H[8 · Recommend best prompt + explanation]
    H --> I[9 · User may edit recommended prompt]
    I --> J[10 · Re-run edited prompt]
    J --> K{Iterative mode?<br/>iteration < 3}
    K -- yes --> L[Refine prompt:<br/>fix the 2 weakest metrics<br/>LLM rewrite or rule-based]
    L --> E
    K -- no / limit --> M([Save to library · store in SQLite · analytics])
```

---

## 4. Use-case diagram

Mermaid has no native UML use-case shape, so actors are drawn as circles and use cases as rounded boxes.

```mermaid
flowchart LR
    Student((Student /<br/>User))
    Researcher((Researcher))
    LLM((LLM Provider))

    subgraph PromptPilot
        UC1([Enter & analyze prompt])
        UC2([Generate optimized prompts])
        UC3([Run prompts & evaluate])
        UC4([View recommendation & explanation])
        UC5([Edit and re-run prompt])
        UC6([Run iterative optimization])
        UC7([Compare two prompts])
        UC8([Save / search / reuse prompts])
        UC9([Upload & manage datasets])
        UC10([Run research experiment])
        UC11([View analytics & hypothesis tests])
        UC12([Export CSV / JSON / report])
        UC13([Configure provider, model, weights])
    end

    Student --> UC1 & UC2 & UC3 & UC4 & UC5 & UC6 & UC7 & UC8 & UC13
    Researcher --> UC9 & UC10 & UC11 & UC12 & UC13
    UC3 --> LLM
    UC10 --> LLM
    UC6 --> LLM
```

---

## 5. Sequence diagram — "Optimize, generate & evaluate"

```mermaid
sequenceDiagram
    actor U as User
    participant V as views/optimizer.py
    participant X as experiment_engine
    participant A as prompt_analyzer
    participant O as prompt_optimizer
    participant L as llm_service
    participant E as evaluation_engine
    participant R as recommendation_engine
    participant D as SQLite (db.py)

    U->>V: Enter prompt, click "Analyze"
    V->>A: analyze_prompt(prompt)
    A-->>V: quality, ambiguity, specificity, weaknesses
    U->>V: Click "Optimize, generate & evaluate"
    V->>X: run_optimization_session(spec, techniques, cfg)
    X->>O: generate_optimized_prompts(spec)
    O-->>X: 8 optimized prompts
    loop original + each technique
        X->>L: safe_generate(prompt)
        L-->>X: response, latency, tokens (or error)
        X->>E: evaluate(original request, response)
        opt hybrid / LLM judge
            E->>L: generate(judge rubric, temperature 0)
            L-->>E: JSON scores (or failure → rule-based fallback)
        end
        E-->>X: 7 scores + weighted overall
    end
    X->>R: recommend(candidates)
    R-->>X: best prompt + explanation
    X->>D: store prompt, optimized prompts, runs, experiment
    X-->>V: session result
    V-->>U: score cards, chart, explanation, editable prompt
```

---

## 6. Database ER diagram

```mermaid
erDiagram
    prompts ||--o{ optimized_prompts : "has variants"
    prompts ||--o{ experiment_runs : "is run as"
    experiments ||--o{ experiment_runs : contains
    experiment_datasets ||--o{ dataset_items : contains
    experiment_datasets |o--o{ experiments : "used by"

    prompts {
        int id PK
        text original_prompt
        text task_category
        text task_id
        text source "optimizer | experiment"
        text created_at
    }
    optimized_prompts {
        int id PK
        int original_prompt_id FK
        text technique
        text optimized_prompt
        int iteration
        real prompt_quality
        real response_score
        text created_at
    }
    experiments {
        int id PK
        text name
        text source
        int dataset_id FK
        text provider
        text model
        int is_demo
        text evaluator_mode
        text config_json "no API keys"
        text status
        int num_runs
        text created_at
        text finished_at
    }
    experiment_runs {
        int id PK
        int experiment_id FK
        int prompt_id FK
        text task_id
        text category
        text technique
        int trial
        text original_prompt
        text optimized_prompt
        text provider
        text model
        int is_demo
        text generated_response
        real relevance_score
        real clarity_score
        real completeness_score
        real instruction_following_score
        real specificity_score
        real structure_score
        real consistency_score
        real overall_score
        text eval_method
        real execution_time
        real optimization_time
        int prompt_tokens
        int completion_tokens
        int token_usage
        text error
        text created_at
    }
    experiment_datasets {
        int id PK
        text dataset_name UK
        text source
        int num_items
        text created_at
    }
    dataset_items {
        int id PK
        int dataset_id FK
        text task_id
        text category
        text original_prompt
        text reference
    }
    saved_prompts {
        int id PK
        text title
        text prompt
        text technique
        text category
        real score
        text notes
        text created_at
        text updated_at
    }
```

---

## 7. Folder structure

```
PromptPilot/
├── app.py                    # Streamlit entry point & sidebar navigation
├── requirements.txt · .env.example · .gitignore · setup.ps1 · run.ps1
├── .streamlit/config.toml    # theme colour, upload limit
├── config/settings.py        # constants, AppConfig, weights, secret masking
├── core/
│   ├── prompt_analyzer.py    # Module 2 – explainable prompt scoring
│   ├── prompt_templates.py   # roles, few-shot examples, context, format rules
│   ├── prompt_optimizer.py   # Module 3 – 8 techniques + iterative refinement
│   ├── llm_service.py        # Gemini / OpenAI / Ollama / Demo with retries & error types
│   ├── evaluation_engine.py  # Module 5 – rule-based + LLM judge + hybrid
│   ├── recommendation_engine.py
│   ├── experiment_engine.py  # pipeline for optimizer and research experiments
│   ├── dataset_loader.py     # CSV validation
│   ├── analytics.py          # statistics & hypothesis tests
│   └── report_generator.py   # Markdown research report from stored data
├── database/db.py · models.py
├── views/                    # one file per page (named views/ so Streamlit does not auto-create a second menu)
├── ui/styles.py · components.py · charts.py
├── utils/metrics.py · helpers.py · export.py
├── datasets/sample_prompts.csv   # 36 prompts, 6 categories
├── tests/                    # pytest suite (+ Streamlit AppTest UI tests)
└── docs/                     # architecture, methodology, user guide, report, viva Q&A
```

### Design decisions

| Decision | Reason |
|---|---|
| `views/` instead of `pages/` | Streamlit automatically turns a `pages/` folder into its own menu, which would duplicate the custom sidebar. |
| REST calls via `requests` instead of vendor SDKs | One small dependency for three providers; explicit control over retries, time-outs and error messages; no SDK version drift. |
| Rule-based analyzer | Every point of the prompt score can be explained in a viva; free, instant and deterministic. |
| Hybrid evaluator with fallback | LLM judges capture meaning; rules give stability and a fallback so evaluation never fails. |
| Responses judged against the *original* request | Keeps the comparison fair: a technique cannot "win" by adding requirements that it then satisfies. |
| New SQLite connection per operation | Safe with Streamlit's re-run model and identical on Windows and Linux. |
| `is_demo` flag on every run | Demo output can never be confused with real LLM output in analytics or exports. |
