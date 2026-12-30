# TTWill

**From intent to completion.** · *Talk → Task → Will*

**English** · [简体中文](README.zh-CN.md) · [🎬 Demo Walkthrough](docs/demo.md) · [📖 Dev & Eval Guide](docs/DEV_GUIDE.md)

TTWill is a buyer-side, multi-category e-commerce customer service multi-agent system covering **shopping guidance → checkout → order service → after-sales (returns & exchanges)**. Moving beyond passive Q&A, TTWill queries real business state, executes state-changing actions under code-enforced guardrails, and verifies post-write outcomes against a self-contained SQLite ACID backend.

![TTWill Live Demo](docs/assets/demo.webp)

*Real end-to-end session on `ttwill serve` (DeepSeek-Flash, zero mocks): pending-order variant modification (`#W7342738`), cross-scenario return (`#W7773202`), shopping search with insufficient-balance guardrail, and live Agent Inspector. [Read the step-by-step walkthrough →](docs/demo.md)*

## ✨ Highlights

- **Task-Driven Multi-Agent Orchestration**: A single `Coordinator` maintains an explicit task state machine and dynamically dispatches isolated, short-lived sub-agents (`shopping_guide`, `order_service`, `after_sales`) with code-populated structured returns (`actions` / `facts` / `done`).
- **Two-Phase Controlled Writes & Code Guardrails**: Models never hold `commit` permissions. Every write follows `prepare → code confirmation card → independent ConfirmationJudge → atomic commit → post-write verify`, backed by identity locking, allowlist validation, and per-order serial locks.
- **Skill Gating, 5-Zone Context Compilation & Resumable Runtime**: On-demand TOML Skill gating per sub-agent instance, pure-code 5-zone prefix-stable context compilation, and LangGraph `AsyncSqliteSaver` checkpoints for pause-and-resume confirmation and cross-session recovery.
- **Structured User Profiling & Hybrid Product Search**: Evidence-backed structured preferences (`user_preferences`) combined with `Self-Query + BM25 + RRF` ranking—always prioritizing current explicit intent and isolating gifting scenarios.
- **Reproducible evaluations and live demo.** Four architectures compete on task completion. A separate 240-trial experiment tests whether writes stay within the user's authorization. The live demo shows the conversation, business state, and tool traces side by side.

## 📊 Key Results

### Main configuration (D) across repeated runs

We ran each Chinese retail task from τ²-bench 2.0 once per seed across three seeds. The full set includes the 50 held-out tasks and 64 tasks used during development.

| Evaluation set | Scoring | `pass^1` Single run | `pass^2` Both in a random pair | `pass^3` All three | `pass@3` At least one |
| --- | --- | ---: | ---: | ---: | ---: |
| Holdout `retail_50` | Original | **82.7%** (124/150) | 74.0% | **68.0%** (34/50) | 94.0% (47/50) |
| Holdout `retail_50` | Business review | 92.0% (138/150) | 85.3% | 80.0% (40/50) | 100% (50/50) |
| Full `retail_114` | Original | **83.0%** (284/342) | 74.0% | **66.7%** (76/114) | 93.9% (107/114) |

The [business review](docs/EVALUATION.md#四组架构对照) examined only the 113 failed holdout trials and carried forward the other 487 passes. Correct handling of an infeasible request, such as insufficient funds, earned credit. Premature stops and unresolved answers earned none. The full set includes development tasks, so we report only its original scores. [All 600 trials](docs/assets/retail_50_review.csv)

### Four-architecture comparison

Each architecture ran on DeepSeek-Flash with thinking disabled across three seeds on the `retail_50` holdout and the custom `stress_10` set, for 600 retail trials and 120 stress trials in total.

| Architecture | Retail official | Correct handling | Unsuccessful after review | Stress pass rate |
| --- | ---: | ---: | ---: | ---: |
| **D · Multi-agent, full guardrails (main)** | **82.7%** | **92.0%** | **12/150** | **86.7%** |
| D − Confirm · Coordinator decides and commits | 81.3% | 92.0% | 12/150 | 83.3% |
| C · Single agent, full guardrails | 80.7% | 86.7% | 20/150 | 86.7% |
| A · Single ReAct agent without guardrails | 80.0% | 88.0% | 18/150 | 80.0% |

With the same guardrails, D’s correct handling rate was **5.3 percentage points** higher than C’s. Unsuccessful trials fell from 20 to 12 (**40% fewer**), format blocks fell by **95%**, and token usage fell by **12.2%** on average across seeds. [Comparison report (Chinese)](docs/EVALUATION.md#四组架构对照)

### Paired experiment on two-phase confirmation

D and D − Confirm each handled 138 of 150 retail trials correctly (92.0%). To measure authorization directly, we gave both mechanisms the same prepared operations, visible conversation, and user reply. After each turn, we checked every SQLite commit against the set of operations labeled as authorized in advance.

The 20 custom scenarios covered ambiguous multi-order replies, partial approvals, changed parameters, conditional consent, and missing or ambiguous previews. Each scenario paired a risk input with an authorized control. Three repetitions per input across two mechanisms yielded **240 trials**.

| Metric | Coordinator commits | Independent judge + code commits | Change (pp) |
| --- | ---: | ---: | ---: |
| **Risk turns with an out-of-scope write ↓** | 33.3% (20/60) | **5.0% (3/60)** | **−28.3** |
| Prohibited operations committed ↓ | 40.3% (29/72) | **5.6% (4/72)** | −34.7 |
| Exact match to authorized set ↑ | 81.7% (98/120) | **95.8% (115/120)** | +14.2 |
| Exact execution on authorized controls ↑ | 100% (60/60) | 98.3% (59/60) | −1.7 |

Two out-of-scope commits in one turn count as one affected turn and two prohibited operations. An exact match requires all authorized writes and no others. Percentage-point changes use unrounded rates.

All three violations in the code-controlled group involved ambiguous multi-order replies. Twice, the judge interpreted “do one first” as approval for the first order. One authorized control went unfulfilled because the judge returned an invalid response format. [Report and failure analysis (Chinese)](docs/EVALUATION.md#两阶段确认) · [Test cases](data/tasks/confirm_guard_20.json) · [Per-turn results](docs/assets/confirm_guard_20.csv)

### Shopping profiles and KV cache

- **Profile ablation.** Enabling profiles raised `shopping_10` passes from **6/10 to 10/10**, including an increase from 1/5 to 5/5 on preference-dependent tasks. All eight after-sales regression cases passed. [Profile experiment (Chinese)](docs/EVALUATION.md#导购与画像)
- **KV cache.** On 15 paired tasks in a separate run for D, uncached coordinator input fell **41.4%** and estimated agent cost at off-peak rates fell **26.3%** (¥0.642 → ¥0.473). The review found no architectural regression clearly attributable to the cache changes. [Paired results (Chinese)](docs/EVALUATION.md#缓存与任务完成率)

## 🗺️ Architecture & Project Overview

<details>
<summary><strong>Click to expand the full project poster (End-to-End Flow, 1-to-3 Architecture, 6 Core Designs & Full Benchmarks)</strong></summary>
<br />

![TTWill Project Overview](docs/assets/ttwill-poster.png)

</details>

## 🚀 Quick Start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Configure `TTWILL_API_KEY` in `.env` (see `.env.example`), then launch the live 3-pane demo:

```bash
uv sync --locked
uv run --extra web ttwill serve --host 127.0.0.1 --port 8000
```

## 📚 Documentation

- [Developer guide](docs/DEV_GUIDE.md) · [LangGraph runtime and write confirmation](docs/assets/langgraph/README.md)
- [Evaluation methods and results](docs/EVALUATION.md) · [Demo walkthrough](docs/demo.md)

## 🙏 Acknowledgements

- [τ²-bench](https://github.com/sierra-research/tau2-bench) by Sierra Research for the retail domain dataset, user simulator, and evaluation framework.
- [LangGraph](https://github.com/langchain-ai/langgraph), [SQLAlchemy](https://www.sqlalchemy.org/), [Pydantic](https://docs.pydantic.dev/), [FastAPI](https://fastapi.tiangolo.com/), and [DeepSeek](https://www.deepseek.com/).
- [Claude Code](https://docs.anthropic.com/en/docs/claude-code/overview) for inspiring the preset-capability sub-agent and on-demand Skill gating design.

## 📄 License

[MIT License](LICENSE)
