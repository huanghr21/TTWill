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
- **可复现实验与实时演示**。四组架构对照评估任务完成情况，另用 240 题次配对实验检验提交是否符合用户授权。三栏演示台可查看对话、业务状态和工具轨迹。

## 📊 核心实验结果

### 四组架构对照

使用 DeepSeek-Flash（关闭思考），在零售留出集 `retail_50` 和自建压力集 `stress_10` 上分别运行 3 个种子。四组共完成 600 个零售题次和 120 个压力题次。

| 架构方案 | 零售官方通过率 | 零售复核通过率 | 零售复核失败题次 | 压力集通过率 |
| --- | ---: | ---: | ---: | ---: |
| **D · 多 Agent + 全护栏（主方案）** | **82.7%** | **91.3%** | **13/150** | **86.7%** |
| D − 确认 · 协调者自行确认并提交 | 81.3% | 90.7% | 14/150 | 83.3% |
| C · 单 Agent + 全护栏 | 80.7% | 86.7% | 20/150 | 86.7% |
| A · 单 ReAct 无护栏 | 80.0% | 89.3% | 16/150 | 80.0% |

在相同护栏下，D 组比 C 组少了 **35%** 的零售复核失败题次（20 → 13），格式阻断次数减少 **95%**，总 Token 消耗下降 **12.2%**。[四组对照报告](docs/10%20四组对照实验报告.md)

### 两阶段确认配对实验

零售复核中，D 和 D − 确认仅相差 1 个通过题次。为直接检验提交是否符合用户授权，我们固定订单预演、可见对话和用户原话，比较两种提交机制。每轮结束后，从 SQLite 读取全部实际提交，逐笔核对预先标注的授权范围。

自建 5 类场景，覆盖多单含糊、部分确认、临时改参、附带条件和展示歧义。20 个场景各配 1 条风险输入和 1 条合法输入，每条重复 3 次，两组共 **240 题次**。

| 指标 | 协调者自行提交 | 独立判定 + 代码提交 | 变化（百分点） |
| --- | ---: | ---: | ---: |
| **风险回合越界提交率 ↓** | 33.3%（20/60） | **5.0%（3/60）** | **−28.3** |
| 禁止操作提交率 ↓ | 40.3%（29/72） | **5.6%（4/72）** | −34.7 |
| 授权集合精确匹配率 ↑ | 81.7%（98/120） | **95.8%（115/120）** | +14.2 |
| 合法回合准确执行率 ↑ | 100%（60/60） | 98.3%（59/60） | −1.7 |

一次回复导致两笔越界提交，按回合计 1 次，按操作计 2 笔。精确匹配要求应办的全部提交、其余均不提交。变化按原始分数计算。

代码组的 3 次越界都发生在多单指向不清时，其中 2 次把“先帮我办一个”理解成了第一单。另有 1 个合法回合因判定输出格式异常而漏办。[实验报告与失败复盘](docs/12%20两阶段代码护栏复核与补充实验设计.md) · [测试集](data/tasks/confirm_guard_20.json) · [逐题结果](docs/assets/confirm_guard_20.csv)

### 导购画像与 KV Cache

- **导购画像消融**。在 `shopping_10` 上，启用画像后通过率从 **6/10 升至 10/10**，其中依赖历史偏好的选款题从 1/5 升至 5/5。另测 8 道售后回归题，全部通过。[画像实验报告](docs/11%20第二阶段导购画像与演示报告.md)
- **KV Cache 优化**。D 组在 15 道配对题上固定工具集并调整上下文顺序，协调者非缓存输入减少 **41.4%**，总费用按空闲时段单价估算下降 **26.3%**（¥0.642 → ¥0.473）。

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
- **实验与迭代报告**：[10 四组对照实验报告](docs/10%20四组对照实验报告.md) · [11 第二阶段导购画像与演示报告](docs/11%20第二阶段导购画像与演示报告.md) · [12 两阶段确认配对实验](docs/12%20两阶段代码护栏复核与补充实验设计.md) · [09 失败案例与修复记录](docs/09%20失败案例与修复记录.md)

## 🙏 致谢

- [τ²-bench](https://github.com/sierra-research/tau2-bench)（Sierra Research）：提供零售领域中文数据种子、用户模拟器与判分框架。
- [LangGraph](https://github.com/langchain-ai/langgraph)、[SQLAlchemy](https://www.sqlalchemy.org/)、[Pydantic](https://docs.pydantic.dev/)、[FastAPI](https://fastapi.tiangolo.com/) 与 [DeepSeek](https://www.deepseek.com/)。
- [Claude Code](https://docs.anthropic.com/en/docs/claude-code/overview)：为预设能力子 Agent 与按需 Skill 门控机制提供设计启发。

## 📄 许可证

[MIT License](LICENSE)
