# PromptPilot — User Guide

## 1. Main workflow
**Enter Prompt → Analyze → Optimize → Generate Responses → Evaluate → Compare → Recommend → Save**

### Prompt Optimizer
1. Open **✨ Prompt Optimizer**. Type a prompt or choose one from **Load an example prompt**.
2. Set the task category, output format, audience, complexity, tone, maximum length (words) and optional constraints
   (separate them with `;`, e.g. `include an example; avoid jargon`).
3. Click **🔍 Analyze prompt**. You will see:
   * the **prompt quality** (0–100), **ambiguity** (lower is better) and **specificity** scores;
   * an **explainable breakdown table** showing how many points each check earned and why;
   * the detected intent, expected output, audience and constraints, and a list of weaknesses.
4. Choose the techniques (**All**, **Default only**, or **Choose…**). Optionally tick *Use the LLM to rewrite prompts in Automatic Refinement*.
5. **👁️ Preview optimized prompts** shows the generated prompts without calling the LLM.
6. **🚀 Optimize, generate & evaluate** runs the original prompt plus every optimized prompt on the selected model and evaluates each response.
7. Read the **recommendation**: best technique, improvement over the original, a bar chart (best in green) and an explanation of *why* it won.
   Expand any row to see the prompt, the response, the per-metric scores with reasons, and the instruction checklist.
8. **Edit the recommended prompt** and click **🔁 Re-run edited prompt** to test your own changes.
9. **🔄 Run iterative optimization** (up to 3 iterations, set in Settings). It shows a line chart of the score per iteration and a diff of what changed each time.
10. **💾 Save prompt** stores the recommended, edited or best iterative prompt in the Prompt Library.

### Prompt Comparison
Shows the latest optimizer session (or any earlier one from the database) as a table with the columns
**Original Prompt | Optimized Prompt | Generated Response | Evaluation Score**, plus improvement %, time and tokens.
Select **Prompt A** and **Prompt B** for a head-to-head comparison: a radar chart, per-metric differences, an explanation, and both responses side by side.

## 2. Demo mode (no API key)
* Select **Demo mode** in Settings (it is the default when no key is found).
* Every response starts with `[DEMO RESPONSE — simulated text …]` and is stored with `is_demo = 1`.
* Evaluation is rule-based only. The LLM judge is never simulated.
* Analytics show a warning, and the research report starts with a banner saying the data is not valid evidence.
* Use demo mode to rehearse the viva demonstration offline. Use a real provider for results you report.

## 3. Configuring a real LLM
| Provider | What to do |
|---|---|
| **Gemini** (recommended) | Create a key at <https://aistudio.google.com/apikey>. Put `GEMINI_API_KEY=...` in `.env` **or** paste it in Settings (it is kept for the session only). Pick a model, e.g. `gemini-3.5-flash`. Click **📃 Fetch my models** to list the models your key can use. |
| **OpenAI** | Set `OPENAI_API_KEY`, then choose a model or type a custom name. |
| **Ollama** | Install from <https://ollama.com>, run `ollama pull llama3.2`, and keep Ollama running. No key needed. |

Click **🔌 Test connection**, then **💾 Apply settings**. Also on the Settings page:
* **Temperature / max tokens.** Some newer models do not accept temperature; PromptPilot automatically retries without it.
* **Evaluator:** Hybrid (default), Rule-based or LLM judge. **Judge model:** leave blank to use the same model, or enter a different one to reduce self-preference bias.
* **Metric weights:** these are normalised to 100 % automatically.
* **Max iterations** (1–3) and the **default technique**.

## 4. Running a research experiment (sample workflow)
1. **🗂️ Dataset Management** → check the *Built-in sample dataset* (36 prompts). To use your own data, download the template,
   fill it in and upload it (columns `task_id, category, original_prompt, expected_output_or_reference`).
2. **🧪 Experiments → New experiment**
   * Dataset: *Built-in sample dataset*
   * Name: `Gemini all techniques 3 trials`
   * Trials: `3` (enables cross-trial consistency)
   * Max prompts: `12` for a first pilot (it takes the same number from each category in turn), then `0` (all)
   * Techniques: all
   * Check the estimate of API calls, then click **🧪 Run experiment**. Use Streamlit's **Stop** button to abort; completed runs are kept.
3. When it finishes, click **📊 Open in Analytics**.
4. **📊 Analytics**
   * **Charts:** technique bar chart with 95 % CI, metric radar, technique × category heatmap, technique-usage pie, time-vs-quality scatter,
     category-wise bars, and the optimization-iteration line chart.
   * **Statistics:** ranking table, paired comparison against the baseline (t-test, Wilcoxon, Holm, effect size, CI), category ranking, descriptive stats.
   * **Hypotheses:** H1–H4 verdicts with evidence.
   * **Research report:** click **Generate**, then **Download (.md)**. Open it in VS Code or Word, or convert it with Pandoc.

## 5. Exporting results
* **Experiments → Past experiments:** select experiments → **Export CSV** / **Export JSON**. The JSON includes the configuration snapshot.
* **Analytics → Statistics:** export the filtered runs as CSV or JSON.
* CSV files are saved in UTF-8 with BOM, so they open correctly in Excel on Windows.

## 6. Prompt Library
Search by title, text or notes; filter by category or technique; sort by date, score or title. Each prompt has a copy
icon (top-right of the code box), **♻️ Reuse** (loads it into the optimizer), **✏️ Edit** and **🗑️ Delete**. Changing a prompt's text clears its stored score, because that score no longer applies.

## 7. Light / dark theme
Open the **⋮** menu (top-right) → **Settings** → **Theme**: Light, Dark or System. All custom styling adapts automatically.
