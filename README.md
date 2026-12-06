# TTWill

**From intent to completion.** · *Talk → Task → Will*

**English** · [简体中文（详细文档）](README.zh-CN.md) · [🎬 Live Demo Walkthrough](docs/demo.md)

TTWill is a buyer-side, multi-category e-commerce customer service multi-agent system covering the full lifecycle of **shopping guidance → checkout → order service → after-sales (returns & exchanges)**. Moving beyond passive Q&A, TTWill queries real business state, executes state-changing operations under code-enforced guardrails, and verifies post-write outcomes against a self-contained SQLite ACID backend.

> 🎬 **Live Demo**: Open [**`docs/demo.md`**](docs/demo.md) to watch a real end-to-end session directly on GitHub (pending-order modification, after-sales return, shopping search, balance guardrail, and live Agent Inspector).

## ✨ Highlights

- **Task-Driven Multi-Agent Orchestration**: A single `Coordinator` maintains an explicit task state machine and dynamically dispatches isolated, short-lived sub-agents (`shopping_guide`, `order_service`, `after_sales`) with code-populated structured returns (`actions` / `facts` / `done`).
- **Two-Phase Controlled Writes & Code Guardrails**: Models never hold `commit` permissions. Every state-changing action follows `prepare → confirmation card → independent ConfirmationJudge → atomic commit → post-write verify`, backed by identity locking, allowlist validation, and per-order serial locks.
- **Skill Gating, 5-Zone Context Compilation & Resumable Runtime**: On-demand TOML Skill gating per sub-agent instance, pure-code 5-zone prefix-stable context compilation, and LangGraph `AsyncSqliteSaver` checkpoints for pause-and-resume confirmation and cross-session recovery.
- **Structured User Profiling & Hybrid Product Search**: Evidence-backed structured preferences (`user_preferences`) combined with `Self-Query + BM25 + RRF` ranking—always prioritizing current explicit intent and isolating gifting scenarios.
- **Reproducible Evaluation & Live 3-Pane Demo**: Evaluated across 4 architectural baselines on `retail_50` (600 runs), `stress_10` (120 runs), and `shopping_10` profile ablation, paired with a zero-Node FastAPI 3-pane live demo.

## 🗺️ Project Overview

![TTWill Project Overview](docs/assets/ttwill-poster.png)

## 🚀 Quick Start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Configure `TTWILL_API_KEY` in `.env` (see `.env.example`), then launch the live 3-pane demo:

```bash
uv sync --locked
uv run --extra web ttwill serve --host 127.0.0.1 --port 8000
```

For full CLI workflows, benchmark reproduction, architecture design docs, and four-group experimental reports, see [README.zh-CN.md](README.zh-CN.md) and the [documentation index](docs/00%20项目定位.md).

## 🙏 Acknowledgements

- [τ²-bench](https://github.com/sierra-research/tau2-bench) by Sierra Research for the retail domain dataset, user simulator, and evaluation framework.
- [LangGraph](https://github.com/langchain-ai/langgraph), [SQLAlchemy](https://www.sqlalchemy.org/), [Pydantic](https://docs.pydantic.dev/), [FastAPI](https://fastapi.tiangolo.com/), and [DeepSeek](https://www.deepseek.com/).
- [Claude Code](https://docs.anthropic.com/en/docs/claude-code/overview) for inspiring the preset-capability sub-agent and on-demand Skill gating design.

## 📄 License

[MIT License](LICENSE)
