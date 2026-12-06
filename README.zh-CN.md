# TTWill

[English](README.md) · **简体中文（详细文档）** · [🎬 实时演示录屏](docs/demo.md)

面向买家的多品类电商客服 Agent：理解意愿，完成所托。

![TTWill 项目全景海报](docs/assets/ttwill-poster.png)

第 0～10 步已全部完成：D 组业务代码完成 F1～F11 定向迭代并于提交 `a36134a` 冻结，随后在提交 `257c365` 补齐 DeepSeek 空闲时段人民币成本统计与 A / C / `D − 确认` 基线（全量 1,047 项离线测试通过）。在 `deepseek-v4-pro`（开思考）模拟用户与 `deepseek-flash`（关思考）Agent 下，已完成全量 114 题 D 组 3-seed 验证（官方 **94.7/114 = 83.0%**、复核 **105.3/114 = 92.4%**），并在留出集 `retail_50` 上完成 **A / C / `D − 确认` / D** 四组 3-seed（600 题次，100% 完跑）正式对照实验：

| 组别（`retail_50`，`seed=0/1/2` 均值） | 官方原分（极差） | 统一复核达成 | 同轮跳过卡片提交 | 提交后代码核验 | Agent 成本 / 50 题（CNY 空闲） | Agent 总 Token（缓存命中） |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A**（单 ReAct） | `40.0/50` (80.0%, 极差 4) | `44.7/50` (89.3%) | `8/213` (3.8%) | `0%` | **`¥0.84`** | `5.54M` (92.8%) |
| **C**（单 Agent + 全护栏） | `40.3/50` (80.7%, 极差 7) | `43.3/50` (86.7%) | **`0/213` (0.0%)** | **`100%`** | `¥2.25` | `8.25M` (80.1%) |
| **`D − 确认`**（多 Agent 无代码确认） | `40.7/50` (81.3%, 极差 4) | `45.3/50` (90.7%) | `47/225` (20.9%) | **`100%`** | `¥1.96` | `6.55M` (80.6%) |
| **D（主方案）**（多 Agent + 全护栏） | **`41.3/50` (82.7%, 极差 2)** | **`45.7/50` (91.3%)** | **`0/222` (0.0%)** | **`100%`** | `¥2.39` | `7.24M` (76.4%) |

多 Agent 隔离的 D 组在正确率（复核 +4.6pp）、协议摩擦（格式阻断 -95%）和总 Token（-12.2%）上全面优于单 Agent C 组；去掉代码确认的 `D − 确认` 组出现 20.9% 同轮跳过卡片提交；D 组相对 A 组的初始 2.8 倍费用差经定位并落地 KV Cache 稳定化（`4b6d249`：固定验证后工具集 + 业务数据前置 + 状态快照后置）后，15 题同种子精确配对实测协调者非缓存输入降低 **41.4%（D）/ 43.3%（C）**，总费用降低 **26.3%（D，相对 A 组 `2.62x → 1.93x`）/ 29.9%（C，`2.38x → 1.67x`）**。随后在自建 10 题“去配合化”边界与安全压力集 `stress_10`（全 4 组 3-seed = 120 题次，100% 完跑）上，D 组对 A 组优势扩大至 **+6.7pp（86.7% vs 80.0%）**，过程审计实证 `D − 确认` 存在 6 次误写（含终态掩盖的误改错单再回滚）且成本反超 D 组，D 组护栏有效拦截 19 次金额冲突、8 次无卡确认、3 次虚假完成与 2 次假回执注入，累计 553 次确认判定 0 例假确认。完整实验分析见[四组对照实验报告](<docs/10 四组对照实验报告.md>)，其余进展见[实施计划](<docs/05 实施计划.md>)、[失败与修复记录](<docs/09 失败案例与修复记录.md>)和[文档导航](<docs/00 项目定位.md#文档导航>)。`retail_50` 无模型参考重放实测 48/50 终态一致，另两题已确认为上游缺陷，原始差异单列保留。

## 第二阶段：导购、结构化画像与实时演示台

第二阶段在保持 MVP 售后状态机与 τ² 快照 100% 兼容的前提下，打通了 **导购检索 → 结构化画像 → 两阶段确认下单 → 订单服务/售后** 全链路，并配备零 Node 三栏实时演示前端（详见 [11 第二阶段导购画像与演示报告](<docs/11 第二阶段导购画像与演示报告.md>)）：

- **商品检索与画像融合**：`search_products`（结构化属性过滤 + 中文属性别名对齐 + BM25 词法召回 + 显式 `avoid` 硬过滤与 `prefer` RRF 排序加权 + 零命中降级）；
- **结构化用户画像**：SQLite `user_preferences` 表 + `get_user_profile` / `upsert_preference`（当前明确需求永远优先于历史画像；送礼/临时条件 `use_profile=False` 且不污染 `long_term`）；
- **两阶段确认下单**：新增 `shopping_guide` 子 Agent 能力与 `skills/create_order/SKILL.md`，复用 `prepare → 代码确认卡片 → ConfirmationJudge → 代码提交 → 写后核验` 护栏，写入真实 `pending` 订单；
- **消融与非回归验证**：自建 `shopping_10` 消融中 `with_profile` 达成 **10/10（100%）** vs `no_profile` **6/10（60%，画像依赖题 5/5 vs 1/5）**，确认卡片护栏 **10/10**，费用反降 2.6%（KV Cache 命中率 88.5%）；`retail_50` 8 题售后非回归 **8/8（100%）**；全量 **1,061 项离线测试** 通过。

```bash
# 运行导购与结构化画像消融评测
uv run ttwill shopping-ablation --tasks data/tasks/shopping_10.json --concurrency 4

# 启动实时三栏演示台（默认 http://127.0.0.1:8000）
uv run --extra web ttwill serve --host 127.0.0.1 --port 8000
```

## 安装与检查

需要 Python 3.12 和 uv。在仓库根目录执行：

```bash
uv python install 3.12
uv sync --locked
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

`uv.lock` 固定依赖版本。运行依赖为 HTTPX（兼容接口请求）、python-dotenv（本地密钥读取）、SQLAlchemy（业务 SQLite 事务）、Pydantic（参数与结构定义）、LangGraph 与 `langgraph-checkpoint-sqlite`（原生异步 SQLite 检查点）；开发依赖为 pytest、Ruff，构建使用 Hatchling。普通业务运行不需要 τ²；离线参考校验单独安装 `bench` 可选依赖。

## 命令行业务入口

从固定中文包初始化一个独立业务库，再按邮箱验证身份并查询。以下数据均来自基准的合成数据：

```bash
uv run ttwill business init --db runs/manual/business.sqlite
uv run ttwill business query --db runs/manual/business.sqlite \
  --email xue.cao2645@example.com --tool get_order_details \
  --args '{"order_id":"#W5918442"}'
uv run ttwill business prepare --db runs/manual/business.sqlite \
  --email xue.cao2645@example.com --tool cancel_pending_order \
  --task-id manual-cancel-1 --revision 1 \
  --args '{"order_id":"#W5918442","reason":"no longer needed"}'
```

准备只记录操作，返回 `operation_id`、`request_key`、原参数、期限与 `preview`，业务数据不变。
检查输出后，在新命令中传入返回的操作 ID 和同一份参数：

```bash
uv run ttwill business commit --db runs/manual/business.sqlite \
  --email xue.cao2645@example.com --operation-id '<准备返回的 operation_id>' \
  --args '{"order_id":"#W5918442","reason":"no longer needed"}'
uv run ttwill business operation --db runs/manual/business.sqlite \
  --email xue.cao2645@example.com --request-key '<准备返回的 request_key>'
```

取消准备使用 `business reject --operation-id ... --reason ...`，同样提供 `--db`、`--email`。
每条命令重新验证身份并保存轨迹；可用 `--config` 指定配置文件。业务库与初始化的来源路径以当前目录为准，轨迹目录以及 `skills/`、`data/source/` 资源目录以配置文件所在目录为准。初始化不覆盖已有业务数据。诊断用的 `business prepare` 会显式加载对应 Skill；子 Agent 则需要自己调用 `load_skill`。

同一任务 ID、修订号和动作产生同一请求标识，跨进程重试返回原操作，重复提交不重复退款。
同一订单在准备至提交、拒绝、过期或确定失败之间只允许一个待提交操作。请求改动或失效后重新办理时递增修订号。
准备有效期由 `[backend].operation_ttl_seconds` 设置，当前开发配置为 900 秒；它不代表用户的对话授权。
这里的显式提交用于后端验收；协调者中的提交走“最近回复展示 → 用户确认 → 代码提交 → 重读核验”的对话流程。

## 离线参考动作校验

```bash
uv sync --locked --extra bench
uv run --extra bench pytest
uv run --extra bench ttwill bench --output runs/reference-001
```

重放目录必须是新目录。每题新建业务库，正常导入固定提交的官方工具执行同一参考动作，
使用官方 `RetailDB.get_hash()` 比较完整终态，同时检查动作返回值和七个读工具。
这一步不调用模型；τ² 导入使用本地成本表。来源、文件校验值和许可证见 [data/README.md](data/README.md)。

2026-11-15 实测：50 题均完成重放，48 题终态及动作返回值一致，七个读工具全部一致，七个写工具均被覆盖。
`21_zh_identity`、`36_zh_identity` 的差异来自上游批量修改商品时复用最后一个规格，
详见[上游差异记录](<docs/07 调研_tau2-bench.md#第-2-步实测差异>)。
完整报告保留所有差异；存在任一终态、动作或读取差异时，命令退出码仍为 1，表示没有达到完全一致。第 2 步验收已接受上述两项已知差异，不将 48/50 改写成 50/50。
这些数据是无模型的后端一致性结果，不是含自然语言断言的 Agent 任务成功率。

## 本体场景验收

```bash
uv run pytest -q tests/acceptance
```

七个场景使用固定中文开发种子、真实政策、SQLite 后端和持久运行时，模型输出按手写脚本提供。检查完整业务终态、逐轮确认、任务修订、跨会话恢复，以及 span、模型文件和账本的关联；不调用真实模型服务。场景清单及保留数据库、对话和轨迹的方法见[验收说明](tests/acceptance/README.md)。

本次验收修复了重复任务快照导致三轮对话提前超预算的问题：持久运行时每次注入一份最新权威快照，保留完整原话和工具往返，默认预算保持不变。提交、拒绝和核验轨迹带上对应任务 ID 与修订，派工记录包含任务说明。本次结果不代表真实模型的任务成功率。

## 单题模型评测

先安装 `bench` 可选依赖。`config.toml` 的 `flash` 档位已配置官方 `https://api.deepseek.com`、API 模型名 `deepseek-flash`，并用 `thinking = { type = "disabled" }` 关闭思考模式；该模型名对应 DeepSeek-V4.1-Flash-1017，见 [官方接入说明](https://api-docs.deepseek.com/zh-cn/)。密钥只写入同目录 `.env` 的 `TTWILL_API_KEY`。本体、模拟用户和判分共用此档位时：

```bash
uv run --extra bench ttwill evaluate --task-id 6_zh_identity \
  --user-tier flash --judge-tier flash --seed 0 --repeat 1 \
  --output runs/step7-task6-attempt-001
```

`6_zh_identity` 是固定中文任务列表中的第一题，用于接入验收。也可在同一配置中增加 `models.user_simulator` 与 `models.evaluator` 档位，省略两个 tier 选项；本体仍用 `flash`，摘要用 `[context].summary_tier`。默认官方对话上限为 100 步（用户和助手各算一步），总时限为 600 秒、在步骤间检查；单次调用另受 `[llm].timeout_seconds` 限制。

入口为整个系统创建独立业务库、检查点与档案。`HalfDuplexAgent` 只转接用户原话和助手文本，不接收隐藏用户场景或参考答案。身份由模型从对话提取并通过真实网关验证；验证成功后，在下一次创建任务的决策前接入检查点，保留本轮已消耗步数。模拟用户使用固定提交的官方中文人设和开场白。`--dataset` 默认 `retail_50`，也接受 `dev_64`、`dev_quick`；题号必须属于所选清单，非空 `initial_state` 会被拒绝。

判分的预测侧直接加载实际业务库快照，参考侧在同源初始库执行官方参考动作。报告分别保留 `db_match`（数据库终态一致）与 `task_success`（含适用自然语言断言的任务成功）。自然语言判分使用显式配置的模型，并保持固定官方提示词、JSON 结构及聚合规则；官方对缺失断言结果的宽松行为也保留，限制见[接入记录](<docs/07 调研_tau2-bench.md#第-7-步接入记录>)。

每次尝试要求新目录，额外保存 `metadata.json`、`task.json`、`initial_database.json`、`final_database.json`、`user_prompt.json`、`simulation.json`、`messages.json` 和 `report.json`；中途失败时保存已产生的产物。配置快照不含密钥，代码及提示资源带内容哈希。全部模型调用进入统一轨迹、原文记录和 `usage.jsonl`，费用以此账本为准，不采用官方轨迹中可能缺失的 `agent_cost`。官方 LiteLLM 的隐式重试和缓存关闭，失败尝试保留；本体统一调用层仍按配置重试。重试耗尽的网络故障、超时或判分中断记为 `completed=false`，不填造任务失败分数。正常完成但业务不成功仍为已完成失败，命令退出码为 1。

2026-11-17 首次真实运行保存在 `runs/step7-deepseek-task6-20261117-attempt-001/`：`completed=true`、`termination_reason=user_stop`、`db_match=false`、`task_success=false`，判分为 0。53 次 API 调用均成功返回，输入 258260、输出 33126、其中缓存输入 169088 token，费用未知。协调者多次违反工具调用约定，随后触发轮数及上下文预算上限；没有提交写操作，最终用户退出。这是已完成判分的业务失败，保留原尝试，不重跑覆盖。

本题没有自然语言断言，因此这次运行没有实际调用判分模型；后续 `60_zh_identity` 冒烟已运行自然语言判分，见 [F2 记录](<docs/09 失败案例与修复记录.md#f2开发快速集首次冒烟2026-11-18>)。`action_checks` 也不能用于本体网关动作覆盖统计，原因见[接入记录](<docs/07 调研_tau2-bench.md#第-7-步接入记录>)。第 7 步已取得要求的真实单题判分，不代表任务表现通过；首次 20 题基线结果见下文，四组对照与正式实验尚未开始，困难评测集仍须按实施计划在 D 组表现调优前冻结。

首轮协议修复已通过离线回归：身份验证前可直接询问信息，派工注明已验证身份，内部停止原因与客服回复分离，纯文本回复只归档一次；`complete_plan(task_ids=[...])` 可在同一次决策内结束计划并分派，仍先独立判定确认和核验。2026-11-18 在 `60`、`88` 上的真实冒烟均完成判分但业务失败，尚未启动 20 题批次；详情及后续修复、复测见 [09 失败案例与修复记录](<docs/09 失败案例与修复记录.md>)。当前关闭思考的配置与该次 `high` 配置不同，结果不作同配置比较；服务返回的 `reasoning_content` 仍完整保存和回传。

2026-11-19 已实现协调者只读查询、标识符入口规范及关闭思考；随后完成确认与分派解耦、相同任务更新不作废操作、模型状态精简和商品变更展示。该轮全量 **810 项离线测试通过**。两题冒烟保存在 `runs/dev-quick-smoke-20261119-r2/`，判分均成功且无上下文超限；88 在明确确认后完成提交核验，达到 20 题运行门槛。60 存在确认模型把价格追问误判为同意的问题，成功分数不能替代授权审计；后续修复与复测见 [09](<docs/09 失败案例与修复记录.md>)。各次冒烟产物保留。

## 开发任务与批量评测

第 9 步先于基线实现：从官方 114 题中排除 `retail_50`，将其余 64 题转换为 `dev_64`，再固定开发快速集 `dev_quick`。快速集默认按种子 `0`、写操作类型与次数分层抽取 **20 题**（允许 15～20）；之后迭代沿用同一清单。开发 64 题实际只有 6 种写工具，快速集覆盖这 6 种及只读、多写题；缺少的支付方式修改由无模型测试补足。来源与人工审阅补充规则见 [data/README.md](data/README.md)。

2026-11-18 离线校验：转换脚本逐字段复现官方 **50/50** 题；开发题参考重放 **61/64** 一致，三题触发第 2 步已发现的上游批量规格缺陷，字段证据见 [第 9 步记录](<docs/07 调研_tau2-bench.md#第-9-步转换与重放记录>)。固定快速集的 20 题全部重放一致，缺陷题仍保留在完整开发集和原始报告中。

以下命令均不调用模型；生成命令仅用于首次创建清单，已有产物会拒绝覆盖：

```bash
uv run --extra bench ttwill convert-tasks --source data/source --output data/tasks
uv run --extra bench ttwill freeze-quick-set --tasks data/tasks --seed 0 --size 20
uv run --extra bench ttwill bench --dataset dev_64 --output runs/dev-reference-001
```

转换会先校验官方中文 50 题，再处理开发题；未审阅的本地化字段写入 `conversion_report.json`，修复前不生成开发集。已有冻结清单时直接使用即可；如需复现转换，使用新的输出目录并先复制 `data/tasks/localization_overrides.json`，随后将该目录传给 `freeze-quick-set --tasks` 和 `bench --tasks`。

已配置模型和本地密钥后，运行真实 D 组快速集：

```bash
uv run --extra bench ttwill evaluate-batch --dataset dev_quick \
  --user-tier flash --judge-tier flash --seed 0 \
  --output runs/dev-quick-001
```

2026-11-19 已按上面的原命令完成首次基线，代码提交为 `76bbc9e`：完成 **20/20**，任务成功 **12/20（60%）**，数据库一致 **13/20（65%）**，未完成 0 题。全批最大请求上下文 57,011 字符，无上下文阻断；仍有回复丢失、确认语义和模拟器/判分问题，详见 [09 基线记录](<docs/09 失败案例与修复记录.md#f2-首次固定-20-题基线2026-11-19>)。此目录已经存在，复测使用新的输出目录，保留题单、种子与配置做配对比较。

F3a（`a182293`）的 `dev-quick-002` 也已完成 20/20，任务成功 60%、DB 一致 65%；24、28 改善，77、96 回退。正文原样发送并用完整回复消除确认歧义，协调者平均每题 21.35 次调用；成功样本仍有政策及表述错误。

F3b（`e0d353a`）通过 **922 项离线测试**，28 冒烟通过；`dev-quick-003` 完成 20/20，任务成功 **45%**、DB 一致 **55%**、未完成 0 题。最大上下文从 F3a 的 56,931 降至 **32,715** 字符，但阶段拒绝、政策误解和遗漏任务后的虚假完成表述仍在，官方分数下降，尚不能冻结 D 组。逐题配对、授权审计与判分疑点见 [09](<docs/09 失败案例与修复记录.md#f3b-真实冒烟与固定-20-题复测2026-11-19>)；本轮跑完只分析并更新文档，没有追加代码修复。

F4（`8ec2b43`）通过 **971 项离线测试**，对齐政策与代码确认的职责、向协调者提供完整动作政策，并实现可持久化的转人工。28、48、开发集 10 冒烟判分通过；10 被模拟器提前结束，实际转接在快速集第 4 题得到验证。`dev-quick-004` 完成 **20/20**，任务成功 **12/20（60%）**、DB 一致 **12/20（60%）**，未完成 0 题；与 003 配对改善 5 题、回退 2 题。最大上下文 **39,527** 字符，无上下文阻断；28 仍漏办第三单并虚构完成，82 也跟随模拟器串演产生不实回复。政策修复有部分收益，尚未达到关闭问题的条件，完整观察与失败归因见 [09 F4 结果](<docs/09 失败案例与修复记录.md#f4-真实运行结果2026-11-20>)。本轮保持关闭思考与原预算，运行后只更新分析和文档。

`--dataset dev_64` 改为全部 64 题。批次按固定清单顺序逐题运行，每题一次，使用独立业务库、检查点和档案；每题启动前比较配置、来源及代码快照，发生变化就中断批次。`--timeout-seconds` 为每题调度软时限，在官方调度步骤之间检查。输出总目录必须不存在；`plan.json` 保存题单、来源摘要、代码与配置、种子，`results.jsonl` 逐题追加，`summary.json` 更新汇总，每题原始产物位于 `attempts/001/` 等目录并保留各自运行及尝试标识。

| 汇总字段 | 含义 |
| --- | --- |
| `completion_rate` | 已完成判分数 / 计划题数 |
| `task_success_rate` | 完整任务成功数 / 已完成判分数，包含适用的自然语言断言 |
| `db_match_rate` | 数据库终态一致数 / 已完成判分数 |
| `infrastructure_incomplete` | 服务异常、超时或判分未完成的题数，保留待后续补跑 |

业务失败计入已完成样本；未完成样本不计入成功率分母，没有完成样本时成功率为 `null`。批次已走完不代表全部样本完成，须同时查看 `completion_rate`。已知服务错误保留产物并继续下一题，编程、读写错误或中断会停止批次并保留此前记录。CLI 全部完成且成功时退出 `0`，存在业务失败时退出 `1`，存在未完成样本时退出 `2`。

本步不自动重跑整题，也不做正式重复采样或 `pass^k`；这些由第 10 步补齐。本体单次模型调用仍遵循原有重试配置，官方模拟与判分的隐式重试关闭。批次入口及真实运行时链路由假模型和本地 HTTP 替身验证，开发集的真实模型表现另行运行并记录。

F4 观察分析可只读复算历史或新批次，输出到独立文件：

```bash
uv run python -m ttwill.bench.diagnostics runs/dev-quick-003 > runs/f4-diagnostics-003.json
```

分析保留无卡片确认短语、按订单与动作关联的完成表述候选和转人工轨迹。候选须逐条人工核对；历史事实、否定句可能误报，不写订单号及词表外的虚构完成可能漏检。政策表述错误及转接是否符合政策也由人工审计，脚本不改原报告或业务数据。

F5（`bc0ad21`）通过 **990 项离线回归**，补齐待确认阶段反馈，并将七类写操作卡片改为办理摘要。`dev-quick-005` 完成 **20/20**，任务成功 **15/20（75%）**、DB 一致 **17/20（85%）**，未完成 0 题；同输入的 9 题从 7/9 → 9/9，另 11 题同时有商品泛称本地化，分开报告。5 次阶段拒绝均下一决策恢复，29 次提交均有真实授权和核验；代码、关闭思考配置与原预算全程冻结。NL 判分争议、姓名拆分、漏任务与串演问题仍保留，详见 [09 F5 结果](<docs/09 失败案例与修复记录.md#f5-真实运行结果2026-11-20>)。

F6～F10 在完整 `dev_64`（64 题，固定 `seed=0`、`flash` 模拟用户）上依次闭环任务字段语义（F6：`68.8%`）、姓名与地址入口校验（F7：`70.3%`）、同单顺序互斥/无卡同意/虚构完成抽取核对与角色标签提醒（F8：`76.6%`）、按响应计步/正文并入转人工/规格汇总（F9：`75.0%`）以及选规格下放/先报有货数/换货差价支付/不可删单件规则（F10：`dev-64-007` 达到官方 **85.9%（55/64）/ DB 89.1%（57/64）**，3 道上游参考缺陷题无缺陷后端 100% 一致）。

F11（`b059f2c`）与收尾（`a36134a`，D 组业务代码冻结提交）补齐 11 道 `dev_64` 属性词本地化、不主动提转人工、卡片金额冲突窄护栏、已核验退款总额入状态（修复 #28 心算差错），并新增全量 114 题入口与离线升级重判命令（`rejudge-batch` 只读产出 `nl_rejudge.json` 与 `review_checklist.{json,md}`，不改动原报告）：

```bash
uv run --extra bench ttwill evaluate-batch --dataset retail_114 \
  --user-tier pro --judge-tier flash --seed 0 \
  --output runs/retail-114-006
uv run --extra bench ttwill rejudge-batch --run runs/retail-114-006 \
  --judge-tier pro --fallback-judge-tier flash_thinking
```

在冻结的 D 组代码上完成 `retail-114-006/007/008-complete` 三组 `pro` 模拟用户全量 114 题评测（均 114/114 完跑）：全量 114 题官方均分 **94.7/114（83.0%，最佳 95）**、复核达成 **105.3/114（92.4%，最佳 107 = 93.9%）**；留出集 `retail_50` 官方均分 **41.3/50（82.7%）**、复核 **45.7/50（91.3%，最佳 94.0%）**；含首轮 `flash` 模拟用户批次 `retail-114-001` 四轮合计 671 次写提交 0 例越权，三轮均败的 7 题全部源于上游缺陷或参考矛盾。完整逐题记录与多 seed 总表见 [09 失败案例与修复记录](<docs/09 失败案例与修复记录.md#f11-多-seed-全量-114-题正式评测pro-模拟用户seed0122026-12-01>)。

## 假模型演示

运行包含关闭重开、身份重验与重新展示的跨会话演示：

```bash
uv run ttwill runtime-demo
```

第一段聊天准备取消订单并暂停；关闭业务库、档案和检查点连接后，第二段聊天打开同一组文件并重新验身份。新聊天先重新展示原操作，下一条“确认”才提交并核验。三轮输出依次为 `pending_confirm → pending_confirm → done`，任务和操作 ID 保持不变，退款只执行一次；输出包含两段轨迹及业务库、检查点、档案的实际路径。

`PersistentRuntime.open_session()` 先用真实网关查找用户，再读取该线程检查点并校验用户与原业务库路径；`send_message()` 通过 LangGraph 的等待节点接收原话。准备成功但检查点尚无操作 ID 时，按任务 ID、修订号和动作找回操作；提交成功但检查点未更新时，恢复只核验，不再次提交。异常中断后新建运行时并重新打开会话，旧聊天的同意不会被重放。

`[context]` 的开发默认值是 `max_chars = 64000`、`data_max_chars = 16000`、`recent_turns = 4`、`summary_tier = "flash"`。预算按消息和工具定义的 JSON 字符数计算，不是 token 数。跨轮只保留实际对话，业务数据按实体保留最新查询；数据区超限先移出最久未读的实体，需要时重新查询。仍超总预算才摘要早期对话，最近 4 轮实际对话保留原文。当前用户原话、任务投影与本轮往返完整保留；无法容纳时明确说明原因并停止本轮。历史摘要和业务参考数据均不构成确认。

当前运行时支持单进程内同一业务任务串行推进，接续新聊天会使旧实例失去推进资格；多个进程不要同时推进同一任务。不同评测任务使用独立业务库和检查点范围。原有的 `coordinator-demo` 仍是直接调用内存协调器的轻量演示。

运行请求与确认的两轮完整对话：

```bash
uv run ttwill coordinator-demo
```

第一轮验证身份并准备取消订单，回复中展示中文办理参数和预期结果；第二轮接收真实入口传入的“确认”，由代码提交，再重新查询订单并核验，任务才变为 `done`。输出包含两轮回复、任务状态、逐操作确认结果、业务库和轨迹路径。演示使用独立业务库与假模型，不需要密钥。

协调者先处理本轮改口和撤销，再独立判定上一回复的完整展示内容。只有仍有效、修订号和参数一致的操作能提交；多个展示项收到范围不明的“好的”时不提交。同单同类诉求聚合，同单不同写操作逐个办理，不同订单可并行。回复中的任务状态和操作详情由代码生成，模型的完成措辞不能覆盖业务事实。

`[agent].max_rounds` 限制每条用户消息的协调决策次数，开发默认 8。身份查询、任务更新、结束计划、分派、回复以及无效决策均计一轮；一次响应可顺序执行多个只读工具，仍计一次决策，含协调工具时只接受一个调用。`dispatch_tasks` 可批量派出不同订单的任务，因此分派轮数也受该上限约束。超限将仍需推进的任务标为 `failed` 并说明原因；已准备且等待用户的操作保留。

单独派发订单服务或售后任务：

```bash
uv run ttwill agent-demo --capability order_service
uv run ttwill agent-demo --capability after_sales
```

每次演示创建独立业务库，用假模型依次查询订单、加载 Skill、准备取消或退货，再返回结构化结果；业务状态保持原样。输出包含 `result`、业务库和轨迹路径，状态应为 `need_confirm`。`actions`、业务事实和待确认参数由网关与后端记录填写；模型只提供 `missing`、`note`，不能填写完成状态或调用提交工具。

子 Agent 的循环由 `[agent].max_steps` 限制，开发默认 12 步。每个工具调用计一步，无工具回复也计一步；超限会返回 `failed`，作废本实例尚未提交的准备项，并记录 guard。实例结束即清除 Skill 加载记录，下一实例重新加载。政策正文保留固定来源中的英文，中文操作要点单独放在 `skills/`。

完整对话轨迹包含 `session → turn → coordinator` 下的任务更新、分派、确认、提交、核验、回复和状态快照；分派下是子 Agent 的模型、工具与护栏记录。查看轨迹，或运行只包含一次模型调用的基础设施演示：

```bash
uv run ttwill demo
uv run ttwill trace runs/<run_id>/traces/<session_id>.jsonl
```

演示会打印实际文件路径和 `session → turn → llm` 树，不需要密钥，也不会访问模型服务。四个演示使用内存配置副本，将全部模型档位固定为 `fake-demo` 和零价格，保留用户配置的运行目录及预算；不修改真实配置文件。演示模型身份、用量和价格不代表真实服务的计量或定价。

运行产物保存在配置指定的目录中，默认是 `runs/`，不进入 Git：

```text
runs/<run_id>/
├── business.sqlite             本次任务的业务记录与准备 / 提交事实
├── checkpoints.sqlite          LangGraph 任务状态与节点进度，唯一任务恢复来源
├── archive.sqlite              只追加的完整消息、事件与历史摘要
├── traces/<session_id>.jsonl    每个 span 的开始和结束事件
├── models/<call_id>-<n>.json    每次尝试的完整请求、响应或错误类型
└── usage.jsonl                 所有会话、重试的用量、费用与延迟
```

相对路径以配置文件所在目录为准；从其他目录启动时传 `ttwill demo --config /绝对路径/config.toml`。轨迹中只保存模型记录的引用，原始请求和响应放在独立文件。查看器会标出尚未结束的 span。

前三个数据库文件由 `runtime-demo` 创建，基础设施演示只创建自身需要的记录。恢复实现使用原生检查点和中断机制，参考 [LangGraph 持久化](https://docs.langchain.com/oss/python/langgraph/persistence)与[中断文档](https://docs.langchain.com/oss/python/langgraph/interrupts)。

## 模型调用

业务代码通过 `LLMClient.complete("flash", messages, tools=...)` 指定档位；实际模型与参数来自 `config.toml`。`FakeModel` 接受响应或错误序列，用于离线测试；`CompatibleModel` 支持非流式 Chat Completions 接口，保留工具调用和服务返回的扩展字段。

切换真实服务时，在配置中填写实际 API `model`、`base_url` 与 `api_key_env`。密钥只写入同目录 `.env`，变量名与 `api_key_env` 一致（参见 `.env.example`）。参数写入 `[models.flash.parameters]`，不能覆盖调用层的模型、消息、工具和流式设置。当前使用 `thinking = { type = "disabled" }` 关闭思考，不再设置 `reasoning_effort`；本体、模拟用户、判分及摘要均使用此 `flash` 档位。统一调用层直接发送 `thinking`，τ² 的 LiteLLM 适配通过 SDK 的 `extra_body` 传入，最终 HTTP 请求体一致，见 [思考模式说明](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)。使用统一调用层的示例：

```python
from pathlib import Path

from ttwill.config import load_config
from ttwill.llm import CompatibleModel, LLMClient
from ttwill.tracing import Trace

# 放在 async 函数内；session_id 每段新聊天使用唯一值。
config = load_config(Path("config.toml"))
trace = Trace(config.runs_dir / "manual-run", "session-001")
async with CompatibleModel(config.root / ".env") as backend:
    client = LLMClient(config, trace, backend)
    with trace.span("session", "模型调用"):
        response = await client.complete("flash", [{"role": "user", "content": "你好"}])
```

每次尝试分别记录耗时和结果；仅传输错误、超时、HTTP 408/429/5xx 重试，鉴权失败和无效响应直接报错。`max_retries` 是首次调用之外的重试次数，等待时间按 `retry_delay_seconds` 指数增加。超时既约束 HTTP 各阶段，也约束单次尝试的总用时。取消操作向上传播，不自动重试。

有用量但缺少价格，或服务未返回用量时，费用记为 `null`，不当作零。提供缓存用量时按缓存单价计算；未配置缓存单价则费用仍为未知。失败尝试也留在账本中，其未知用量不会伪造为零。价格均为配置估算，并非服务端结算金额。

DeepSeek 当前按高峰和低峰时段计费，固定单价不能覆盖两种时段，因此本次配置暂不填写价格，完整保存输入、缓存输入和输出 token，费用保留 `null`；费率和时段见 [官方价格表](https://api-docs.deepseek.com/quick_start/pricing/)。需要费用估算时应注明所采用的时段及单价，不把未知费用填成零。

真实接口已完成上述单题调用，自动测试继续使用 HTTPX 模拟传输或假模型。协议参考 [DeepSeek Chat Completions 文档](https://api-docs.deepseek.com/api/create-chat-completion/)，超时语义参考 [HTTPX 文档](https://www.python-httpx.org/advanced/timeouts/)。
