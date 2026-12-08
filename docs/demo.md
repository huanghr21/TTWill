# 🎬 TTWill Live Demo Walkthrough

[← Back to README](../README.md) · [简体中文主页](../README.zh-CN.md) · [开发与评测手册](DEV_GUIDE.md)

This recording captures a **real end-to-end multi-turn session** on `ttwill serve` (powered by DeepSeek-Flash with thinking disabled, zero mock responses), sped up across LLM waiting intervals while preserving every confirmation card and Inspector transition.

![TTWill Live Demo](assets/demo.webp)

---

## What Happens in This Session

1. **Pending Order Policy Check & Two-Phase Variant Swap (`#W7342738`)**
   - The buyer asks to drop a water bottle from pending order `#W7342738`.
   - `Coordinator` enforces policy (pending orders cannot remove a single item) and offers in-stock stainless-steel / glass upgrades.
   - `order_service` sub-agent prepares a **code-generated confirmation card** (price diff `+¥5.88` via gift card). After user confirmation, `ConfirmationJudge → commit → verify_operation` completes atomically—updating the left pane to `pending (item modified)` and gift card balance `¥511.00 → ¥505.12`.

2. **Cross-Scenario After-Sales Return (`#W7773202`)**
   - In the same thread, the buyer requests returning a pair of hiking boots (`¥1,655.99`).
   - `Coordinator` locates delivered order `#W7773202`, dispatches `after_sales` for a **second confirmation card**, commits and verifies post-write (`return requested`), and reports the verified refund amount.

3. **Shopping Search, Insufficient-Balance Guardrail & Clean Opt-Out**
   - Continuing in the same session, the buyer asks for a cost-effective laptop; `search_products` retrieves and recommends the `¥16,046.59` model.
   - When the buyer chooses gift-card payment, TTWill checks real balance (`¥505.12 < ¥16,046.59`) and blocks invalid checkout instead of hallucinating success. Once the buyer opts out, TTWill creates no order and accurately recaps all completed tasks.

4. **Real-Time Observability (Right Pane · Agent Inspector)**
   - Live authoritative task state machine (`modify_pending_order_items` & `return_delivered_order_items` → `done`), full `[tool]` / `[guard]` / `[confirmation] judge` / `[verification]` trace timeline, **87.5% KV Cache hit rate**, and **¥0.0708 total cost across 39 LLM calls**.

---

## Run Locally

```bash
uv sync --locked
uv run --extra web ttwill serve --host 127.0.0.1 --port 8000
```
