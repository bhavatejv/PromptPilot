# Viva Preparation — Questions & Answers

## A. Project basics
**1. What is PromptPilot in one sentence?**
A system that analyses a prompt, automatically creates improved versions with eight prompting techniques, runs them on
an LLM, scores the answers on seven metrics and recommends the best prompt. Its research module tests which techniques work best for which tasks.

**2. What problem does it solve?**
LLM answer quality depends on prompt wording, and most users improve prompts by trial and error without measuring anything. PromptPilot automates the improvement and makes the comparison measurable and repeatable.

**3. What is a prompt? What is prompt engineering?**
A prompt is the input text given to an LLM. Prompt engineering means designing that input (instructions, context, examples, format) to get better outputs *without* retraining the model.

**4. What is an LLM?**
A Large Language Model: a neural network, usually a Transformer, trained on very large amounts of text to predict the next token. Because it is so general, it can follow instructions for many tasks.

**5. Why Streamlit?**
It turns Python scripts into interactive web apps with very little code. That suits an ML project: one language, fast iteration and built-in widgets.

## B. Techniques
**6. Explain zero-shot vs few-shot prompting.**
Zero-shot gives only an instruction. Few-shot adds worked input→output examples so the model can copy the pattern (in-context learning, Brown et al., 2020).

**7. Why does role-based prompting help?**
Assigning a role ("You are a senior software engineer") makes the model use that domain's vocabulary, depth and conventions.

**8. What is structured prompting?**
Splitting the prompt into labelled sections (Role, Task, Context, Constraints, Output Format) so no requirement is missed and the model can parse it easily.

**9. What is chain-of-thought prompting, and why is yours "inspired"?**
CoT asks the model to produce intermediate reasoning steps, which improves multi-step reasoning (Wei et al., 2022). Ours asks for key steps and a *concise justification* with a labelled final answer, rather than a long hidden monologue.

**10. Context-enriched vs constraint-based?**
Context-enriched adds background, the audience and the *purpose* (the "why"). Constraint-based adds explicit, checkable *rules* (length, format, tone, scope, accuracy).

**11. How does automatic refinement work?**
It is a loop. Analyse the prompt → find its weaknesses → fix them (an LLM rewrite, or rule-based fixes if that fails) → re-analyse. A change is kept only if the score does not drop, and the loop runs at most 3 times. In iterative mode, the *response* scores are the feedback: the two weakest metrics become new instructions.

**12. How is that related to published research?**
It is a simplified version of the feedback ideas in APE (Zhou et al., 2023), ProTeGi's natural-language "gradients" (Pryzant et al., 2023) and OPRO (Yang et al., 2024). We use one prompt, no training data and few iterations, so it is cheap enough for interactive use.

## C. Analysis & evaluation
**13. How is the prompt-quality score calculated? Is it AI?**
No. It is a transparent sum of 7 checks worth 100 points in total: clear instruction (20), adequate detail (15), context (15), output format (15), audience (10), constraints (15), low vagueness (10). Each check shows its points and the reason.

**14. What are ambiguity and specificity scores?**
Ambiguity starts at 100; each clarity cue (verb, format, audience, constraints, context, length) subtracts points and vague words add them. Specificity rewards length, format, audience, constraints and numbers, and penalises vague words.

**15. Which seven metrics evaluate a response?**
Relevance, clarity, completeness, instruction following, specificity, structure, consistency. They are combined by configurable weights (default 20/15/20/20/10/10/5 %).

**16. How do you measure relevance without a human?**
Keyword coverage (the share of the request's important words that appear in the answer) and TF-IDF cosine similarity between request and answer, plus similarity to a reference answer if the dataset has one.

**17. What is TF-IDF? What is cosine similarity?**
TF-IDF weights a word by how often it appears in a document, discounted by how common it is across documents. Each text becomes a vector, and cosine similarity measures the angle between two vectors (1 = same direction, 0 = unrelated).

**18. What is ROUGE-L?**
An overlap metric based on the Longest Common Subsequence between the response and a reference. We use its F1 (balancing precision and recall) for completeness when a reference answer exists.

**19. What is the Flesch Reading Ease score?**
206.835 − 1.015 × (words / sentence) − 84.6 × (syllables / word). Higher means easier to read. We use it for clarity.

**20. What is an LLM judge, and what are its problems?**
An LLM that scores another LLM's answer using a rubric. It approximates human preference well (Zheng et al., 2023) but can favour longer answers, the first-shown answer, or its own outputs. We mitigate this with a rubric that says "don't reward length", hybrid blending with rules, an optional separate judge model, and by labelling all scores as estimates.

**21. Why judge against the original request and not the optimized prompt?**
Fairness. If each answer were judged against its own prompt, a technique could add extra requirements and then get credit for meeting them. Judging every answer against the same original request compares like with like.

**22. How is consistency measured?**
With repeated trials, it is the average pairwise TF-IDF similarity between the trial answers. With one trial, it is internal consistency: one list style, consistent headings, no repeated sentences, and cohesive paragraphs.

**23. What happens if the judge fails?**
The app catches the error (rate limit, bad JSON after one retry, no key) and falls back to rule-based scores. It records why, so the app never crashes and never invents scores.

## D. Research & statistics
**24. What is your research question and hypotheses?**
How do prompt-engineering techniques affect quality, relevance, completeness and consistency across task categories? H1: optimized prompts beat the original. H2: effectiveness differs by category. H3: structured prompts improve instruction following and completeness. H4: quality gains cost extra time.

**25. Why a paired test?**
Each prompt is run with every technique, so the scores come in matched pairs. A paired test removes the variation caused by some prompts simply being easier than others, which makes it more powerful than an unpaired test.

**26. Why both a t-test and Wilcoxon?**
The t-test assumes roughly normal differences. Wilcoxon signed-rank is non-parametric and robust to skew and outliers. When both agree, the conclusion is more trustworthy.

**27. What is the Holm correction?**
When many techniques are tested, some will look significant by chance. Holm–Bonferroni adjusts the p-values step by step to control the family-wise error rate. It is less conservative than plain Bonferroni.

**28. What is Cohen's d_z and a confidence interval?**
d_z = mean difference ÷ standard deviation of the differences, a size of effect that does not depend on sample size. A 95 % CI is a range that, across repeated experiments, would contain the true mean difference 95 % of the time.

**29. Why average the trials before testing?**
Trials of the same prompt are not independent. Treating them as separate samples (pseudo-replication) would make the p-values look better than they really are.

**30. How do you test H2?**
For each technique, we compute the gain over baseline per prompt and compare those gains across categories with a Kruskal–Wallis test (a non-parametric one-way ANOVA), Holm-corrected. We also report the best technique per category.

**31. Did you prove your hypotheses?**
Hypotheses are never "proven". The app reports whether the stored data *supports* them at α = 0.05, and it shows "insufficient data" below 5 paired prompts. ⏳ *State your actual verdicts here.*

## E. Implementation & engineering
**32. How does the app call Gemini?**
An HTTPS POST to `…/v1beta/models/{model}:generateContent` with the key in the `x-goog-api-key` header (never in the URL). The JSON body holds the prompt and generation settings. The response text and `usageMetadata` token counts are parsed out.

**33. How do you handle rate limits and failures?**
Retries with exponential back-off on HTTP 429/5xx (respecting `Retry-After`), time-outs, and typed errors that each have a friendly message. Fatal errors (bad key, unknown model) stop an experiment immediately. Every page is wrapped so one error never crashes the app.

**34. How are API keys protected?**
They live only in `.env` or session memory. They are never written to the database, logs or exports; the database even refuses a configuration that contains a key. A redaction filter removes key-like strings from error messages, and the UI shows only a masked key.

**35. What is demo mode, and why isn't it cheating?**
It is an offline simulator for demonstrations. Every response is prefixed `[DEMO RESPONSE …]` and stored with `is_demo = 1`, analytics warn about it, and the report says demo data is not evidence. It is never presented as LLM output.

**36. Why SQLite?**
It is serverless, built into Python, a single file and portable to Windows. That is ideal for a single-user academic app, and it still supports relational tables and foreign keys.

**37. How did you test the project?**
70+ pytest tests: analyzer, techniques, refinement, metrics, weighted scoring, judge parsing and fallback, mocked HTTP for every provider (success, retry, rate limit, time-out, invalid model, parameter fallback), database CRUD, CSV validation, experiments, statistics and the report. A Streamlit `AppTest` suite clicks through every page.

**38. How is the experiment reproducible?**
Every experiment stores a JSON snapshot of the configuration (model, temperature, weights, techniques, trials, dataset hash), and the prompt transformations are deterministic. Running the same dataset and settings again regenerates the same optimized prompts. LLM outputs remain stochastic, which is why we use trials.

## F. Critical thinking
**39. What are the main limitations?**
The scores are automated estimates. Results are model- and dataset-specific. The templates are generic. The keyword-based analyzer can miss unusual phrasing. Statistical power depends on the number of prompts.

**40. What would you improve next?**
A human-evaluation module to validate the automatic scores, embedding-based similarity, beam search over many candidates with a validation set, task-specific graders (e.g. unit tests for code), and multi-model comparisons with cost tracking.

**41. Can optimization make a prompt worse?**
Yes. For simple, well-specified prompts, extra instructions can add noise or verbosity. The system reports this honestly: the original can win, and the explanation lists any trade-offs.
