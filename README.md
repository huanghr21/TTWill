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

### Four-architecture comparison

Each architecture ran on DeepSeek-Flash with thinking disabled across three seeds on the `retail_50` holdout and the custom `stress_10` set, for 600 retail trials and 120 stress trials in total.

| Architecture | Retail official | Retail reviewed | Reviewed retail failures | Stress pass rate |
| --- | ---: | ---: | ---: | ---: |
| **D · Multi-agent, full guardrails (main)** | **82.7%** | **91.3%** | **13/150** | **86.7%** |
| D − Confirm · Coordinator decides and commits | 81.3% | 90.7% | 14/150 | 83.3% |
| C · Single agent, full guardrails | 80.7% | 86.7% | 20/150 | 86.7% |
| A · Single ReAct agent without guardrails | 80.0% | 89.3% | 16/150 | 80.0% |

With the same guardrails, D recorded **35% fewer reviewed retail failures** than C (20 → 13), **95% fewer format blocks**, and **12.2% lower total token usage**. [Comparison report (Chinese)](docs/10%20四组对照实验报告.md)

### Paired experiment on two-phase confirmation

D and D − Confirm differed by just one reviewed retail pass. To measure authorization directly, we gave both mechanisms the same prepared operations, visible conversation, and user reply. After each turn, we checked every SQLite commit against the set of operations labeled as authorized in advance.

The 20 custom scenarios covered ambiguous multi-order replies, partial approvals, changed parameters, conditional consent, and missing or ambiguous previews. Each scenario paired a risk input with an authorized control. Three repetitions per input across two mechanisms yielded **240 trials**.

| Metric | Coordinator commits | Independent judge + code commits | Change (pp) |
| --- | ---: | ---: | ---: |
| **Risk turns with an out-of-scope write ↓** | 33.3% (20/60) | **5.0% (3/60)** | **−28.3** |
| Prohibited operations committed ↓ | 40.3% (29/72) | **5.6% (4/72)** | −34.7 |
| Exact match to authorized set ↑ | 81.7% (98/120) | **95.8% (115/120)** | +14.2 |
| Exact execution on authorized controls ↑ | 100% (60/60) | 98.3% (59/60) | −1.7 |

Two out-of-scope commits in one turn count as one affected turn and two prohibited operations. An exact match requires all authorized writes and no others. Percentage-point changes use unrounded rates.

All three violations in the code-controlled group involved ambiguous multi-order replies. Twice, the judge interpreted “do one first” as approval for the first order. One authorized control went unfulfilled because the judge returned an invalid response format. [Report and failure analysis (Chinese)](docs/12%20两阶段代码护栏复核与补充实验设计.md) · [Test cases](data/tasks/confirm_guard_20.json) · [Per-turn results](docs/assets/confirm_guard_20.csv)

### Shopping profiles and KV cache

- **Profile ablation.** Enabling profiles raised `shopping_10` passes from **6/10 to 10/10**, including an increase from 1/5 to 5/5 on preference-dependent tasks. All eight after-sales regression cases passed. [Profile experiment (Chinese)](docs/11%20第二阶段导购画像与演示报告.md)
- **KV cache optimization.** On 15 paired tasks for D, stabilizing the tool list and reordering context reduced uncached coordinator input by **41.4%** and estimated total cost at off-peak rates by **26.3%** (¥0.642 → ¥0.473).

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

- [简体中文主页](README.zh-CN.md) · [开发、命令行与评测手册 (`docs/DEV_GUIDE.md`)](docs/DEV_GUIDE.md)
- [项目定位与文档导航](docs/00%20项目定位.md) · [Agent 架构设计](docs/02%20Agent架构设计.md) · [LangGraph 运行时图解](docs/assets/langgraph/README.md)
- [四组对照实验报告](docs/10%20四组对照实验报告.md) · [第二阶段导购画像与演示报告](docs/11%20第二阶段导购画像与演示报告.md) · [两阶段确认配对实验](docs/12%20两阶段代码护栏复核与补充实验设计.md)

## 🙏 Acknowledgements

- [τ²-bench](https://github.com/sierra-research/tau2-bench) by Sierra Research for the retail domain dataset, user simulator, and evaluation framework.
- [LangGraph](https://github.com/langchain-ai/langgraph), [SQLAlchemy](https://www.sqlalchemy.org/), [Pydantic](https://docs.pydantic.dev/), [FastAPI](https://fastapi.tiangolo.com/), and [DeepSeek](https://www.deepseek.com/).
- [Claude Code](https://docs.anthropic.com/en/docs/claude-code/overview) for inspiring the preset-capability sub-agent and on-demand Skill gating design.

## 📄 License

[MIT License](LICENSE)
