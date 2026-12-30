# TTWill 开发与评测手册

[中文主页](../README.zh-CN.md) · [运行时图解](assets/langgraph/README.md) · [评测结果](EVALUATION.md) · [演示说明](demo.md)

## 安装与检查

在仓库根目录使用 Python 3.12 和 uv。离线测试和假模型演示都不需要模型密钥。

```bash
uv python install 3.12
uv sync --locked
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## 假模型演示

以下入口会创建独立运行目录。建议先用 `runtime-demo` 查看跨会话确认，再用 `trace` 读取输出给出的轨迹文件。

```bash
uv run ttwill runtime-demo
uv run ttwill coordinator-demo
uv run ttwill agent-demo --capability order_service
uv run ttwill agent-demo --capability after_sales
uv run ttwill demo
uv run ttwill trace 'runs/<run_id>/traces/<session_id>.jsonl'
```

- `runtime-demo` 模拟关闭聊天、恢复检查点并重新验证身份。新会话先展示待办，收到确认后提交，三轮状态依次为 `pending_confirm → pending_confirm → done`。
- `coordinator-demo` 在内存中演示取消订单。`agent-demo` 只执行查询、加载 Skill 和准备操作，返回 `need_confirm`。`demo` 单独演示模型调用和轨迹记录。
- 同一业务任务在单进程内串行推进。恢复时按任务、修订号和动作对账。若业务库已提交而检查点尚未更新，恢复时只做核验。

## 命令行业务入口

从固定中文包初始化一个独立业务库，再按邮箱验证身份并查询。示例使用基准中的合成数据。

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
检查预览后，把返回的标识填入下方命令，提交时使用相同参数。

```bash
uv run ttwill business commit --db runs/manual/business.sqlite \
  --email xue.cao2645@example.com --operation-id '<准备返回的 operation_id>' \
  --args '{"order_id":"#W5918442","reason":"no longer needed"}'
uv run ttwill business operation --db runs/manual/business.sqlite \
  --email xue.cao2645@example.com --request-key '<准备返回的 request_key>'
```

取消准备使用 `business reject --operation-id ... --reason ...`，同样提供 `--db`、`--email`。

初始化不会覆盖已有数据。每条业务命令重新验证身份。相同任务 ID、修订号和动作对应同一 `request_key`，重试时复用原操作。改动请求后重新办理需递增修订号。同一订单最多保留一个待提交操作，准备有效期由 `[backend].operation_ttl_seconds` 设置。这里的手动提交用于后端验收，实际对话还会检查本轮授权。

## 离线验收与参考动作重放

```bash
uv run pytest -q tests/acceptance
uv sync --locked --extra bench
uv run --extra bench pytest
uv run --extra bench ttwill bench --output runs/reference-001
```

[场景验收](../tests/acceptance/README.md)使用脚本化模型输出和真实 SQLite 后端，覆盖逐轮确认、任务修订、跨会话恢复与终态检查。参考动作重放需要 `bench` 依赖。每题独立建库，对比官方 `RetailDB.get_hash()`、动作返回值和读工具结果。[数据版本与许可证](../data/README.md)

历史重放中 48/50 题的数据库终态及动作返回值一致。第 21、36 题的差异与参考实现批量修改商品时复用最后一个规格有关。有差异时命令退出码为 1。这项检查衡量后端一致性，Agent 任务通过率另行计算。

## 模型评测

将 `TTWILL_API_KEY` 写入仓库根目录的 `.env`，配置示例见 [`.env.example`](../.env.example)。实时演示、模型评测和升级重判会调用模型并产生费用。每次评测都应指定新的输出目录。实时演示可独立运行。

```bash
uv run --extra web ttwill serve --host 127.0.0.1 --port 8000
```

### 开发任务与批量评测

```bash
uv run --extra bench ttwill evaluate --dataset retail_50 --task-id 6_zh_identity \
  --group D --user-tier pro --judge-tier flash --seed 0 --repeat 1 \
  --output runs/single-001

uv run --extra bench ttwill evaluate-batch --dataset dev_quick \
  --group D --user-tier pro --judge-tier flash --seed 0 \
  --output runs/dev-quick-001
```

`dev_quick` 和 `dev_64` 用于开发。复现[四组对照](EVALUATION.md#四组架构对照)时，将 `--dataset` 设为 `retail_50` 或 `stress_10`，将 `--group` 分别设为 `A`、`C`、`D_no_confirm`、`D`，每个组合使用种子 0、1、2。历史零售主实验在缓存改动之前完成，当前版本重新运行可能得到不同结果。

每题独立使用业务库、检查点和档案。批次包含题单及配置快照 `plan.json`、逐题记录 `results.jsonl` 和汇总 `summary.json`。单题产物在 `attempts/001/` 等目录中，包含对话 `messages.json`、初末数据库快照和判分报告 `report.json`。

| 汇总字段 | 含义 |
| --- | --- |
| `completion_rate` | 已完成判分数 / 计划题数 |
| `task_success_rate` | 完整任务成功数 / 已完成判分数，包含适用的自然语言断言 |
| `db_match_rate` | 数据库终态一致数 / 已完成判分数 |
| `infrastructure_incomplete` | 服务异常、超时或判分未完成的题数，保留待后续补跑 |

先检查完成率。业务失败计入成功率分母，未完成的题次单列。批量命令退出码 0 表示全部成功，1 表示有业务失败，2 表示有未完成的题次。

### 费用与复核

```bash
uv run --extra bench ttwill cost-report --batch-dir runs/dev-quick-001 --summary-only
uv run --extra bench ttwill rejudge-batch --batch-dir runs/dev-quick-001 --checklist-only
uv run --extra bench ttwill rejudge-batch --batch-dir runs/dev-quick-001 --tiers pro flash_thinking
```

前两条命令按已有记录计算费用或生成复核清单。第三条会调用模型重判失败的自然语言断言。原判检查结束状态、业务库终态和适用的自然语言断言。升级重判仅作佐证。[业务处置正确率](EVALUATION.md#四组架构对照)按[逐题计分表](assets/retail_50_review.csv)独立汇总，按组别对 `business_correct` 取平均值即可复算。费用按 `config.toml` 的静态价格和 `usage.jsonl` 估算，分别列出 Agent、模拟用户与判分用量。缺失用量或价格时费用可能未知。

### 确认边界和导购画像

```bash
uv run --extra bench python -m ttwill.bench.confirm_guard runs/confirm-dev-001 --pilot
uv run --extra bench python -m ttwill.bench.confirm_guard runs/confirm-formal-001
uv run --extra bench python -m ttwill.bench.confirm_audit runs/confirm-formal-001
uv run ttwill shopping-ablation --tasks data/tasks/shopping_10.json --concurrency 4
```

`confirm_guard` 可加 `--offline` 只生成快照。`confirm_audit` 从已完成批次的业务库读取提交记录，生成审计和配对统计。也可以直接查看[确认实验逐回合结果](assets/confirm_guard_20.csv)和[画像消融结果](EVALUATION.md#导购与画像)。

## 运行产物

运行产物默认保存在 `runs/`，该目录已由 Git 忽略。`runtime-demo` 的目录示例如下。

```text
runs/<run_id>/
├── business.sqlite             本次任务的业务记录与准备 / 提交事实
├── checkpoints.sqlite          LangGraph 任务状态与节点进度，唯一任务恢复来源
├── archive.sqlite              只追加的完整消息、事件与历史摘要
├── traces/<session_id>.jsonl    每个 span 的开始和结束事件
├── models/<call_id>-<n>.json    每次尝试的完整请求、响应或错误类型
└── usage.jsonl                 所有会话、重试的用量、费用与延迟
```

相对路径以配置文件所在目录为准。轨迹只保存模型记录的引用，原始请求和响应位于独立文件。分享轨迹前请检查对话、业务快照和请求内容。
