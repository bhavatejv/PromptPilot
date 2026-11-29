"""SQLite schema for PromptPilot (see docs/architecture.md for the ER diagram)."""

SCHEMA_VERSION = 1

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS prompts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    original_prompt TEXT NOT NULL,
    task_category   TEXT NOT NULL DEFAULT 'General',
    task_id         TEXT,
    source          TEXT NOT NULL DEFAULT 'optimizer',      -- optimizer | experiment
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS optimized_prompts (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    original_prompt_id INTEGER NOT NULL REFERENCES prompts(id) ON DELETE CASCADE,
    technique          TEXT NOT NULL,
    optimized_prompt   TEXT NOT NULL,
    iteration          INTEGER NOT NULL DEFAULT 0,
    prompt_quality     REAL,        -- analyzer score of the prompt itself
    response_score     REAL,        -- overall score of the response (iterative optimisation)
    created_at         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiment_datasets (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL UNIQUE,
    source       TEXT NOT NULL,          -- builtin | upload
    num_items    INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_items (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id      INTEGER NOT NULL REFERENCES experiment_datasets(id) ON DELETE CASCADE,
    task_id         TEXT NOT NULL,
    category        TEXT NOT NULL,
    original_prompt TEXT NOT NULL,
    reference       TEXT
);

CREATE TABLE IF NOT EXISTS experiments (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    name           TEXT NOT NULL,
    source         TEXT NOT NULL DEFAULT 'experiment',   -- experiment | optimizer
    dataset_id     INTEGER REFERENCES experiment_datasets(id) ON DELETE SET NULL,
    provider       TEXT NOT NULL,
    model          TEXT NOT NULL,
    is_demo        INTEGER NOT NULL DEFAULT 0,
    evaluator_mode TEXT NOT NULL,
    config_json    TEXT NOT NULL,        -- reproducibility snapshot (no API keys)
    status         TEXT NOT NULL DEFAULT 'running',      -- running | completed | failed | stopped
    num_runs       INTEGER NOT NULL DEFAULT 0,
    created_at     TEXT NOT NULL,
    finished_at    TEXT
);

CREATE TABLE IF NOT EXISTS experiment_runs (
    id                          INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id               INTEGER REFERENCES experiments(id) ON DELETE CASCADE,
    prompt_id                   INTEGER REFERENCES prompts(id) ON DELETE SET NULL,
    task_id                     TEXT,
    category                    TEXT,
    technique                   TEXT NOT NULL,
    trial                       INTEGER NOT NULL DEFAULT 1,
    original_prompt             TEXT NOT NULL,
    optimized_prompt            TEXT NOT NULL,
    provider                    TEXT NOT NULL,
    model                       TEXT NOT NULL,
    is_demo                     INTEGER NOT NULL DEFAULT 0,
    generated_response          TEXT,
    relevance_score             REAL,
    clarity_score               REAL,
    completeness_score          REAL,
    instruction_following_score REAL,
    specificity_score           REAL,
    structure_score             REAL,
    consistency_score           REAL,
    overall_score               REAL,
    eval_method                 TEXT,
    execution_time              REAL,
    optimization_time           REAL,
    prompt_tokens               INTEGER,
    completion_tokens           INTEGER,
    token_usage                 INTEGER,
    error                       TEXT,
    created_at                  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS saved_prompts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    title      TEXT NOT NULL,
    prompt     TEXT NOT NULL,
    technique  TEXT NOT NULL DEFAULT 'original',
    category   TEXT NOT NULL DEFAULT 'General',
    score      REAL,
    notes      TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_experiment ON experiment_runs(experiment_id);
CREATE INDEX IF NOT EXISTS idx_runs_technique ON experiment_runs(technique);
CREATE INDEX IF NOT EXISTS idx_items_dataset ON dataset_items(dataset_id);
"""

RUN_SCORE_COLUMNS = [
    "relevance_score", "clarity_score", "completeness_score", "instruction_following_score",
    "specificity_score", "structure_score", "consistency_score",
]

# Sample prompts for the Prompt Library (no scores: they have not been evaluated yet).
SAMPLE_SAVED_PROMPTS = [
    ("Explain recursion to beginners", "Explain recursion in programming to a beginner using one everyday analogy and one short Python example. Keep it under 200 words.", "original", "Education"),
    ("Code review checklist", "You are a senior software engineer. Review the following Python function for bugs, readability and edge cases, and return your findings as a numbered list ordered by severity.", "role_based", "Coding"),
    ("Structured meeting summary", "### Role\nYou are a professional editor.\n\n### Task\nSummarise the meeting notes below.\n\n### Constraints\n- Under 150 words\n- Neutral tone\n\n### Output Format\nOne-sentence overview, then 3-5 bullet points with owners and deadlines.", "structured", "Summarization"),
    ("Logic puzzle solver", "Solve the following logic puzzle. Break it into smaller parts, show the key steps briefly as a numbered list, and end with a clearly labelled final answer.", "chain_of_thought", "Reasoning"),
    ("Polite follow-up email", "Write a polite follow-up email to a client who has not replied to a proposal sent two weeks ago. Include a subject line, keep it under 120 words, and end with a clear call to action.", "constraint_based", "Professional Writing"),
]
