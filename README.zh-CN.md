# TTWill

**From intent to completion · 理解意愿，完成所托**（*Talk → Task → Will*）

[English](README.md) · **简体中文** · [🎬 实时演示详解](docs/demo.md) · [📖 开发与评测手册](docs/DEV_GUIDE.md)

TTWill 是面向买家的多品类电商客服多 Agent 系统，打通 **导购检索 → 两阶段下单 → 订单服务 → 退换货售后** 完整链路。它不止于“对话给建议”，而是围绕自建 SQLite ACID 业务后端，实现 **查真实状态 → 代码护栏受控办理 → 写后重读核验** 的端到端闭环。

![TTWill 实时演示](docs/assets/demo.webp)

*`ttwill serve` 真实端到端多轮演示（DeepSeek-Flash 关思考，零 Mock）：待发货订单政策核查与改规格（`#W7342738`）、跨场景已送达退货（`#W7773202`）、导购检索与礼品卡余额不足护栏拦截，以及右栏 Agent Inspector 实时可观测。 [查看分步说明 →](docs/demo.md)*

## ✨ 核心亮点

- **任务驱动多 Agent 编排**：单个 `Coordinator` 维护显式任务状态机，动态按单并发派发 3 类空白上下文短生命周期子 Agent（`shopping_guide` / `order_service` / `after_sales`），`actions / facts / done` 全由代码从网关回填，避免转述篡改事实。
- **两阶段受控写与代码护栏**：模型绝不持有 `commit` 提交权；全部 8 项写操作强制走「`prepare` 预演 → 代码生成确认卡片暂停 → 独立 `ConfirmationJudge` 判定用户原话 → 代码原子 `commit` → 重读库 `verify` 标 `done`」闭环，叠加会话身份锁定、白名单入口校验与同单串行锁。
- **Skill 按需门控、五区上下文编译与可暂停运行时**：子 Agent 实例须先 `load_skill` 才在网关解锁对应写工具；每轮纯代码按“稳定在前、可变在后”五区编译上下文；依托 LangGraph `AsyncSqliteSaver` 检查点与确定性 `request_key` 统一支撑出卡暂停与跨会话幂等对账。
- **结构化用户画像与混合检索导购**：以带 `source / evidence / scope` 的结构化画像表替代自由文本画像，结合 `Self-Query + BM25 + RRF` 混合检索——当前明确需求永远优先于历史偏好，送礼场景自动隔离不污染长期画像。
- **可复现多维对照评测与实时三栏演示台**：完成留出集 `retail_50`（600 题次）、去配合化压力集 `stress_10`（120 题次）与 `shopping_10` 画像消融评测，配备零 Node FastAPI 三栏实时演示与观测前端。

## 📊 核心实验结果

在 DeepSeek-Flash（关思考）下完成 `retail_50` 3-seed（600 题次）与自建去配合化压力集 `stress_10` 3-seed（120 题次）四组对照：

| 架构方案 | `retail_50` 官方原分 | `retail_50` 统一复核 | 零售同轮准备并提交 | `stress_10` 达成 | 压力集未匹配参考动作的提交 |
| --- | :---: | :---: | :---: | :---: | :---: |
| **D · 多 Agent + 全护栏（主方案）** | **82.7%** | **91.3%** | **0.0%** | **86.7%** | 3 次 |
| `D − 确认` · 去掉代码确认卡片 | 81.3% | 90.7% | 20.9% | 83.3% | 6 次 |
| **C** · 单 Agent + 全护栏 | 80.7% | 86.7% | 0.0% | 86.7% | 3 次 |
| **A** · 单 ReAct 无护栏 | 80.0% | 89.3% | 3.8% | 80.0% | 3 次 |

- **多 Agent 隔离收益（D vs C）**：同护栏下复核达成 **+4.6 pp**、真实失败 **-35%**（20 → 13）、协议格式阻断 **-95%**、总 Token **-12.2%**。
- **两阶段确认配对实验**。固定预演和用户原话，对比协调者自持提交工具与独立判定、代码提交。在 5 类自建场景中，风险回合越界提交率从 **33.3%（20/60）降至 5.0%（3/60）**，合法回合准确执行率从 60/60 变为 59/60。每组 20 条风险输入和 20 条合法输入各重复 3 次。[逐题数据](docs/assets/confirm_guard_20.csv)
- **写操作复核**。D 组在零售留出集与压力集共 180 题次展示 325 笔预演。296 笔提交均有授权判定记录且通过写后核验。29 笔作废中，13 笔对应用户明确改口。同轮率只反映执行时序，参考差异包含用户要求的纠正。详见[复核与配对实验结果](<docs/12 两阶段代码护栏复核与补充实验设计.md>)。
- **画像消融与 KV Cache 调优**：`shopping_10` 结构化画像消融达成 **10/10（100%）vs 6/10（60%）**（个性化题 **+80 pp**，冲突覆盖与送礼隔离 **0 误杀**，售后非回归 **8/8**）；前缀稳定化使协调者非缓存输入 **-41.4%**、总费用 **-26.3%**（空闲时段单题均费 ¥0.019–¥0.032）。

## 🗺️ 架构与项目全景海报

<details>
<summary><strong>点击展开完整项目全景海报（全链路交互、1 分 3 架构图、六大核心设计与完整实验矩阵）</strong></summary>
<br />

![TTWill 项目全景海报](docs/assets/ttwill-poster.png)

</details>

## 🚀 快速启动

需要 Python 3.12 与 [uv](https://docs.astral.sh/uv/)。在根目录 `.env` 中配置 `TTWILL_API_KEY`（参见 `.env.example`），一键启动实时三栏演示台：

```bash
uv sync --locked
uv run --extra web ttwill serve --host 127.0.0.1 --port 8000
```

## 📚 完整文档导航

- **命令行与复现手册**：[开发、命令行与评测手册 (`docs/DEV_GUIDE.md`)](docs/DEV_GUIDE.md)
- **定位与架构设计**：[00 项目定位](docs/00%20项目定位.md) · [02 Agent 架构设计](docs/02%20Agent架构设计.md) · [04 用户画像约定](docs/04%20用户画像约定.md) · [LangGraph 运行时图解](docs/assets/langgraph/README.md)
- **实验与迭代报告**：[10 四组对照实验报告](docs/10%20四组对照实验报告.md) · [11 第二阶段导购画像与演示报告](docs/11%20第二阶段导购画像与演示报告.md) · [09 失败案例与修复记录](docs/09%20失败案例与修复记录.md)

## 🙏 致谢

- [τ²-bench](https://github.com/sierra-research/tau2-bench)（Sierra Research）：提供零售领域中文数据种子、用户模拟器与判分框架。
- [LangGraph](https://github.com/langchain-ai/langgraph)、[SQLAlchemy](https://www.sqlalchemy.org/)、[Pydantic](https://docs.pydantic.dev/)、[FastAPI](https://fastapi.tiangolo.com/) 与 [DeepSeek](https://www.deepseek.com/)。
- [Claude Code](https://docs.anthropic.com/en/docs/claude-code/overview)：为预设能力子 Agent 与按需 Skill 门控机制提供设计启发。

## 📄 许可证

[MIT License](LICENSE)
