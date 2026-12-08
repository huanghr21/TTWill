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
- **Reproducible Benchmarks & Live 3-Pane Demo**: Evaluated across 4 architectural baselines (`retail_50` 600 runs, `stress_10` 120 runs, `shopping_10` profile ablation) with a zero-Node FastAPI 3-pane live demo.

## 📊 Key Results

Evaluated on DeepSeek-Flash (thinking disabled) with 3-seed controlled runs on `retail_50` (600 runs) and adversarial stress set `stress_10` (120 runs):

| Architecture Variant | `retail_50` Official | `retail_50` Reviewed | Skip-Card Writes | `stress_10` Pass | Stress Miswrites |
| --- | :---: | :---: | :---: | :---: | :---: |
| **D · Multi-Agent + Full Guardrails (Main)** | **82.7%** | **91.3%** | **0.0%** | **86.7%** | **0** |
| `D − Confirm` · Multi-Agent w/o Code Card | 81.3% | 90.7% | 20.9% | 83.3% | 6 |
| **C** · Single-Agent + Full Guardrails | 80.7% | 86.7% | 0.0% | 86.7% | 0 |
| **A** · Single ReAct w/o Guardrails | 80.0% | 89.3% | 3.8% | 80.0% | No Verify Guard |

- **Multi-Agent Isolation (D vs C)**: **+4.6 pp** reviewed accuracy, **-35%** real failures (20 → 13), **-95%** format blocks, and **-12.2%** total tokens.
- **Confirmation Safety & Guardrails**: **0 false confirmations** across **553** `ConfirmationJudge` calls (**732** operation-level judgments); `D − Confirm` exposed **20.9%** skip-card commits and **6** silent/rollback miswrites on `stress_10` (causing higher rework cost than D).
- **Profile Ablation & KV Cache Optimization**: `shopping_10` structured-profile ablation reached **10/10 (100%) vs 6/10 (60%)** (**+80 pp** on preference-dependent tasks, **0** false blocks on overrides/gifting, **8/8** after-sales non-regression); prefix stabilization cut coordinator uncached input by **-41.4%** and total cost by **-26.3%** (down to ¥0.019–¥0.032/task at DeepSeek off-peak pricing).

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
- [四组对照实验报告](docs/10%20四组对照实验报告.md) · [第二阶段导购画像与演示报告](docs/11%20第二阶段导购画像与演示报告.md)

## 🙏 Acknowledgements

- [τ²-bench](https://github.com/sierra-research/tau2-bench) by Sierra Research for the retail domain dataset, user simulator, and evaluation framework.
- [LangGraph](https://github.com/langchain-ai/langgraph), [SQLAlchemy](https://www.sqlalchemy.org/), [Pydantic](https://docs.pydantic.dev/), [FastAPI](https://fastapi.tiangolo.com/), and [DeepSeek](https://www.deepseek.com/).
- [Claude Code](https://docs.anthropic.com/en/docs/claude-code/overview) for inspiring the preset-capability sub-agent and on-demand Skill gating design.

## 📄 License

[MIT License](LICENSE)
