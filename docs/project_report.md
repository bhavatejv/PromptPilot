# PromptPilot: An Intelligent Prompt Engineering and Optimization System Using Large Language Models
*Project report draft. Sections marked ⏳ must be completed with your own experiment results from the app.*

---

## Abstract
Large Language Models (LLMs) can perform a wide range of language tasks, but the quality of their answers depends
heavily on how the request (the *prompt*) is phrased. Writing effective prompts is still mostly trial and error. This
project presents **PromptPilot**, a working system that automates and measures prompt improvement. PromptPilot
(i) analyses a user's prompt with an explainable, rule-based scoring method that reports quality, ambiguity, specificity and missing
information; (ii) generates optimized versions with eight prompting techniques: zero-shot, role-based, few-shot,
structured, chain-of-thought-inspired, context-enriched, constraint-based and iterative automatic refinement;
(iii) executes all versions on a configurable LLM (Google Gemini, OpenAI or a locally hosted Ollama model);
(iv) evaluates each response on seven dimensions using a hybrid of rule-based NLP metrics and an LLM judge;
and (v) recommends the best prompt with an explanation. A research module runs within-subject experiments over a
36-prompt dataset spanning six task categories with repeated trials. It stores all results in SQLite and tests four
hypotheses using paired t-tests, Wilcoxon signed-rank tests, Holm correction and Kruskal–Wallis tests.
⏳ *Add one or two sentences summarising your actual findings here after running the experiments.*

**Keywords:** prompt engineering, large language models, automatic prompt optimization, LLM-as-a-judge, evaluation metrics

---

## 1. Introduction
LLMs such as Gemini and GPT are used for teaching, coding, summarising and writing. Small changes in wording, such as
adding a role, an example or an output format, can noticeably change the answer. Prompt engineering is the practice of
designing inputs that steer a model toward the desired output without changing the model's parameters. Because the
space of possible prompts is huge and evaluation is subjective, users need tools that (a) suggest improvements and
(b) measure whether those improvements actually help.

## 2. Problem statement
Users typically write short, under-specified prompts. They do not know which prompting technique suits their task, and
they lack an objective, repeatable way to compare alternatives. Existing research methods for automatic prompt
optimization usually need labelled training data and many model calls, which puts them out of reach for everyday users and students.

## 3. Objectives
1. Develop an automated prompt optimization system.
2. Implement different prompt engineering strategies.
3. Evaluate prompt performance using a multi-dimensional evaluation framework.
4. Compare prompting strategies across task categories.
5. Identify the most effective prompting strategy for each task category.
6. Analyze the trade-off between output quality and response time.

## 4. Literature review
**In-context learning and few-shot prompting.** Brown et al. (2020) showed that a sufficiently large language model can
perform new tasks from a natural-language instruction plus a few examples placed in the prompt, with no gradient updates.
This established prompting as a way of "programming" LLMs, and it is the basis of PromptPilot's few-shot technique.

**Reasoning-oriented prompting.** Wei et al. (2022) found that prompting large models to produce intermediate reasoning
steps improves performance on arithmetic, commonsense and symbolic reasoning tasks. Kojima et al. (2022) showed that a
simple zero-shot cue to reason step by step also helps. PromptPilot's chain-of-thought-*inspired* technique asks for
structured steps and a concise justification rather than hidden reasoning.

**Surveys and taxonomies.** Schulhoff et al. (2024) carried out a systematic, PRISMA-based review that defines a shared
vocabulary and a taxonomy of 58 text-based prompting techniques, together with practical guidance. Sahoo et al. (2024)
organise prompt-engineering techniques by application area and summarise their strengths and weaknesses. These surveys
guided the selection of the eight techniques and the analyzer's checks (clear instruction, context, format, audience, constraints).

**Automatic prompt optimization.** Zhou et al. (2023) proposed the Automatic Prompt Engineer (APE): an LLM proposes candidate
instructions and the one that maximises a score function is selected. Pryzant et al. (2023) introduced
natural-language "gradients": the LLM criticises the current prompt using errors on a minibatch, and the prompt is edited
in the opposite direction, guided by beam search. Yang et al. (2024) proposed Optimization by PROmpting (OPRO), in which
an LLM is shown the history of previous prompts and their scores and asked to propose better ones. PromptPilot's
iterative refinement borrows the core idea of these methods (use evaluation feedback to rewrite the prompt), but it works
on a single prompt without labelled training data and is limited to three iterations to keep cost low.

**Evaluating generated text.** Reference-based metrics such as ROUGE (Lin, 2004) measure overlap with a reference answer
but correlate weakly with human judgement on open-ended tasks. Zheng et al. (2023) studied *LLM-as-a-judge* and reported
high agreement between strong LLM judges and human preferences. They also documented position, verbosity and
self-enhancement biases. Liu et al. (2023) proposed G-Eval, which uses an LLM with a form-filling rubric, and noted a possible
bias of LLM evaluators toward LLM-generated text. PromptPilot therefore combines rule-based metrics with a rubric-based
judge, labels all scores as estimates, and lets the user choose a separate judge model.

**Research gap.** The surveys describe the techniques but do not provide a tool, and the optimization methods target benchmark
accuracy with training data. PromptPilot fills a practical gap: an explainable, end-to-end, reproducible system that
analyses, optimizes, executes, evaluates and statistically compares prompting techniques across task categories.

## 5. Methodology
See [`methodology.md`](methodology.md) for full details. Summary:
* **Design:** within-subject experiment. Each prompt is run as written (baseline) and with each technique, on the same model and settings, with 1–5 trials.
* **Metrics:** relevance, clarity, completeness, instruction following, specificity, structure, consistency (each 0–100), combined into a weighted overall score.
* **Evaluator:** hybrid of rule-based metrics (TF-IDF cosine, keyword coverage, ROUGE-L, Flesch readability, format checks) and an LLM judge (60/40 by default), with automatic fallback.
* **Statistics:** trial-averaged paired comparisons (t-test, Wilcoxon), 95 % CIs, Cohen's d_z, Holm correction, Kruskal–Wallis for category effects.

## 6. System architecture
See [`architecture.md`](architecture.md) for the system architecture, data-flow, flowchart, use-case, sequence and ER diagrams. The system has three layers:
a Streamlit presentation layer (9 pages); a core service layer (analyzer, optimizer, LLM service, evaluator, recommender,
experiment engine, analytics) that has no UI dependency; and a SQLite data layer.

## 7. Algorithm
```
PromptPilot-Optimize(p, preferences, techniques, model):
    A ← Analyze(p)                                   # explainable checks → quality, weaknesses
    C ← { original: p } ∪ { t: Transform_t(p, preferences, A) for t in techniques }
    for each (t, prompt) in C:
        r_t ← LLM(model, prompt)                     # retries, error handling
        s_t ← Evaluate(original request p, r_t)      # 7 metrics, weighted overall
    best ← argmax_t s_t.overall
    return best, Explain(best, original), all results

Iterative-Refine(p, k ≤ 3):
    for i = 0..k:
        r ← LLM(p); s ← Evaluate(r)
        W ← two lowest metrics of s
        p ← LLM-Rewrite(p, W)  or  RuleFix(p, W)     # fallback guarantees progress
    return prompt with highest s.overall
```

## 8. Implementation
Python 3.10+ · Streamlit · Plotly · SQLite · pandas · scikit-learn · SciPy · requests. Gemini is called via
`POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`, with the key in the `x-goog-api-key` header.
OpenAI and Ollama are reached through their chat endpoints. The test suite contains 70+ automated tests.

## 9. Results ⏳
> Run the experiments described in `methodology.md` §4, then copy the tables and verdicts from **Analytics → Research report**
> into this section. Do **not** use demo-mode numbers. Suggested sub-sections:
> 9.1 Experiment setup (model, temperature, dataset, trials) · 9.2 Technique ranking table and bar chart · 9.3 Metric radar
> 9.4 Technique × category heatmap · 9.5 Paired comparison table · 9.6 Hypotheses H1–H4 verdicts · 9.7 Time vs quality · 9.8 Example prompts and responses

*Awaiting experimental data.*

## 10. Discussion ⏳
Interpret the results. Which techniques helped which categories, and why? Where did optimization not help? How large were the effects?
How much did they cost in time and tokens? Mention any disagreements between the rule-based and judge scores.

## 11. Limitations
Automated scores are estimates. LLM judges can be biased. Results are specific to the model and dataset. Template techniques are generic.
Statistical power depends on sample size. (See README → Limitations.)

## 12. Conclusion ⏳
PromptPilot shows that prompt analysis, optimization, execution, evaluation and comparison can be automated in one
explainable and reproducible system. ⏳ *State which hypotheses your data supported, and the best technique per category.*

## 13. Future scope
Human evaluation; embedding-based similarity; beam search over candidates with a validation set; task-specific graders
(unit tests for code, exact match for QA); multi-model experiments with cost tracking; prompt versioning and team sharing; cloud deployment.

---

## References
1. Brown, T. B., Mann, B., Ryder, N., et al. (2020). Language Models are Few-Shot Learners. *Advances in Neural Information Processing Systems 33 (NeurIPS 2020).* arXiv:2005.14165. https://arxiv.org/abs/2005.14165
2. Wei, J., Wang, X., Schuurmans, D., et al. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. *NeurIPS 2022.* arXiv:2201.11903. https://arxiv.org/abs/2201.11903
3. Kojima, T., Gu, S. S., Reid, M., Matsuo, Y., & Iwasawa, Y. (2022). Large Language Models are Zero-Shot Reasoners. *NeurIPS 2022.* arXiv:2205.11916. https://arxiv.org/abs/2205.11916
4. Schulhoff, S., Ilie, M., Balepur, N., et al. (2024). The Prompt Report: A Systematic Survey of Prompt Engineering Techniques. arXiv:2406.06608. https://arxiv.org/abs/2406.06608
5. Sahoo, P., Singh, A. K., Saha, S., Jain, V., Mondal, S., & Chadha, A. (2024). A Systematic Survey of Prompt Engineering in Large Language Models: Techniques and Applications. arXiv:2402.07927. https://arxiv.org/abs/2402.07927
6. Zhou, Y., Muresanu, A. I., Han, Z., Paster, K., Pitis, S., Chan, H., & Ba, J. (2023). Large Language Models Are Human-Level Prompt Engineers. *ICLR 2023.* arXiv:2211.01910. https://arxiv.org/abs/2211.01910
7. Pryzant, R., Iter, D., Li, J., Lee, Y. T., Zhu, C., & Zeng, M. (2023). Automatic Prompt Optimization with "Gradient Descent" and Beam Search. *Proceedings of EMNLP 2023*, pp. 7957–7968. https://doi.org/10.18653/v1/2023.emnlp-main.494
8. Yang, C., Wang, X., Lu, Y., Liu, H., Le, Q. V., Zhou, D., & Chen, X. (2024). Large Language Models as Optimizers. *ICLR 2024.* arXiv:2309.03409. https://arxiv.org/abs/2309.03409
9. Zheng, L., Chiang, W.-L., Sheng, Y., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *NeurIPS 2023 Datasets and Benchmarks Track.* arXiv:2306.05685. https://arxiv.org/abs/2306.05685
10. Liu, Y., Iter, D., Xu, Y., Wang, S., Xu, R., & Zhu, C. (2023). G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment. *Proceedings of EMNLP 2023*, pp. 2511–2522. https://doi.org/10.18653/v1/2023.emnlp-main.153
11. Lin, C.-Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries. *Text Summarization Branches Out (ACL Workshop)*, pp. 74–81. https://aclanthology.org/W04-1013/
12. Flesch, R. (1948). A New Readability Yardstick. *Journal of Applied Psychology*, 32(3), 221–233. https://doi.org/10.1037/h0057532
13. Google AI for Developers. Gemini API reference — models and generateContent. https://ai.google.dev/api
