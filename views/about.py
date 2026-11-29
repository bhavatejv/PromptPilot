"""About Project page."""
from __future__ import annotations

import streamlit as st

from config.settings import AppConfig, BASE_DIR
from core.analytics import HYPOTHESES
from database.db import Database
from ui.components import hero

FLOWCHART_DOT = """
digraph G {
  rankdir=TB; node [shape=box, style="rounded,filled", fillcolor="#EEEAFE", fontname="Helvetica", fontsize=11];
  start [label="1. Receive original prompt", shape=oval, fillcolor="#D6F5E6"];
  analyze [label="2. Analyze prompt\\n(rule-based checks)"];
  weak [label="3. Identify weaknesses\\nambiguity · missing context · no constraints\\nunclear format · poor task definition"];
  gen [label="4. Generate optimized prompts\\nZero-shot · Role · Few-shot · Structured\\nCoT-inspired · Context · Constraint · Auto-refine"];
  run [label="5. Execute each prompt on the selected LLM"];
  eval [label="6. Evaluate responses\\n7 metrics · rule-based + LLM judge"];
  cmp [label="7. Compare weighted scores"];
  rec [label="8. Recommend best prompt"];
  edit [label="9. User edits prompt (optional)"];
  rerun [label="10. Re-run edited prompt"];
  iter [label="Iterate? (max 3)", shape=diamond, fillcolor="#FFF1DC"];
  refine [label="Refine prompt using\\nweakest metrics"];
  save [label="Save to library & analytics", shape=oval, fillcolor="#D6F5E6"];
  start -> analyze -> weak -> gen -> run -> eval -> cmp -> rec -> edit -> rerun -> iter;
  iter -> refine [label="yes"]; refine -> run;
  iter -> save [label="no / limit reached"];
}
"""


def render(db: Database, cfg: AppConfig) -> None:
    hero("About PromptPilot", "An Intelligent Prompt Engineering and Optimization System Using Large Language Models — BE CSE (AI & ML) project.")
    t = st.tabs(["Overview", "Algorithm", "Modules", "Research design", "References"])
    with t[0]:
        st.markdown("""
### Abstract
Large Language Models (LLMs) are highly sensitive to how a request is phrased. PromptPilot is a working system that
takes a user's basic prompt, analyses its weaknesses with an explainable rule-based scorer, automatically generates
improved versions using eight prompt-engineering techniques, executes every version on a configurable LLM
(Google Gemini, OpenAI or a local Ollama model), evaluates each response on seven quality dimensions and recommends
the best prompt. A research module runs controlled experiments over a dataset of prompts with repeated trials,
stores every result in SQLite and tests four hypotheses with paired statistical tests.

### Problem statement
Writing effective prompts is a trial-and-error process. Users rarely know which technique (role, examples,
structure, constraints…) will help for their task, and they lack an objective way to compare results.

### Objectives
1. Develop an automated prompt optimization system.
2. Implement different prompt engineering strategies.
3. Evaluate prompt performance using a multi-dimensional evaluation framework.
4. Compare prompting strategies across task categories.
5. Identify the most effective prompting strategy for each task category.
6. Analyze the trade-off between output quality and response time.

### Technology stack
Python · Streamlit · Plotly · SQLite · pandas · scikit-learn · SciPy · requests (Gemini / OpenAI / Ollama REST APIs) · pytest
""")
    with t[1]:
        st.markdown("### Prompt optimization flowchart")
        try:
            st.graphviz_chart(FLOWCHART_DOT)
        except Exception:
            st.code(FLOWCHART_DOT, language="dot")
        st.markdown("""
**Iterative refinement (feedback loop).** After a prompt is run and evaluated, the two lowest-scoring metrics are
turned into targeted instructions (for example low *Structure* → "Organise the answer with headings or lists").
With a real LLM, the model itself rewrites the prompt to fix those weaknesses (a light version of the
"textual gradient" idea of Pryzant et al., 2023); otherwise rule-based fixes are applied. The loop stops after at
most 3 iterations and the best-scoring prompt is kept.
""")
    with t[2]:
        st.markdown("""
| Module | Purpose | Input → Output | Implementation |
|---|---|---|---|
| Prompt Analysis | Explain what is weak in a prompt | prompt → quality, ambiguity, specificity, weaknesses | `core/prompt_analyzer.py` (7 weighted checks) |
| Prompt Optimization | Generate improved prompts | prompt + preferences → 8 optimized prompts | `core/prompt_optimizer.py`, `core/prompt_templates.py` |
| LLM Service | Run prompts on a model | prompt → response, latency, tokens | `core/llm_service.py` (REST, retries, error types) |
| Evaluation | Score responses | request + response → 7 metric scores + overall | `core/evaluation_engine.py`, `utils/metrics.py` |
| Recommendation | Pick and explain the best | scored candidates → best + explanation | `core/recommendation_engine.py` |
| Experiments | Systematic testing | dataset × techniques × trials → stored runs | `core/experiment_engine.py` |
| Analytics | Statistics & charts | stored runs → KPIs, tests, report | `core/analytics.py`, `core/report_generator.py` |
""")
        st.markdown("See `docs/architecture.md`, `docs/methodology.md` and `docs/user_guide.md` in the project folder for full details and diagrams.")
    with t[3]:
        st.markdown("**Research question:** How does the application of different prompt engineering techniques influence the quality, "
                    "relevance, completeness, and consistency of responses generated by Large Language Models across different task categories?")
        for k, v in HYPOTHESES.items():
            st.markdown(f"- **{k}:** {v}")
        st.markdown("""
**Design.** Within-subject: every prompt in the dataset is run with the original wording (baseline) and with each
technique, on the same model and settings, optionally with repeated trials. Scores are averaged over trials, then
compared with paired t-tests and Wilcoxon signed-rank tests, with Holm correction across techniques. Category
effects are tested with Kruskal–Wallis. Hypotheses are evaluated only from stored data — never assumed.
""")
    with t[4]:
        st.markdown("""
1. Schulhoff, S. et al. (2024). *The Prompt Report: A Systematic Survey of Prompt Engineering Techniques.* arXiv:2406.06608. https://arxiv.org/abs/2406.06608
2. Sahoo, P., Singh, A. K., Saha, S., Jain, V., Mondal, S., & Chadha, A. (2024). *A Systematic Survey of Prompt Engineering in Large Language Models: Techniques and Applications.* arXiv:2402.07927. https://arxiv.org/abs/2402.07927
3. Zhou, Y. et al. (2023). *Large Language Models Are Human-Level Prompt Engineers.* ICLR 2023. arXiv:2211.01910. https://arxiv.org/abs/2211.01910
4. Pryzant, R., Iter, D., Li, J., Lee, Y. T., Zhu, C., & Zeng, M. (2023). *Automatic Prompt Optimization with "Gradient Descent" and Beam Search.* EMNLP 2023, pp. 7957–7968. https://aclanthology.org/2023.emnlp-main.494/
5. Yang, C. et al. (2024). *Large Language Models as Optimizers.* ICLR 2024. arXiv:2309.03409. https://arxiv.org/abs/2309.03409
6. Wei, J. et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* NeurIPS 2022. arXiv:2201.11903. https://arxiv.org/abs/2201.11903
7. Brown, T. et al. (2020). *Language Models are Few-Shot Learners.* NeurIPS 2020. arXiv:2005.14165. https://arxiv.org/abs/2005.14165
8. Zheng, L. et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 2023 Datasets & Benchmarks. arXiv:2306.05685. https://arxiv.org/abs/2306.05685
9. Liu, Y., Iter, D., Xu, Y., Wang, S., Xu, R., & Zhu, C. (2023). *G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment.* EMNLP 2023, pp. 2511–2522. https://aclanthology.org/2023.emnlp-main.153/
10. Lin, C.-Y. (2004). *ROUGE: A Package for Automatic Evaluation of Summaries.* ACL Workshop on Text Summarization Branches Out. https://aclanthology.org/W04-1013/
""")
