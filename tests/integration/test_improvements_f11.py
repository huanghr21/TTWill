"""F11 回归测试：#11 不主动提转人工、#14 金额冲突拦截、#16 离线重判与复核清单、retail_114。"""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from ttwill.agents.retail import build_registry
from ttwill.backend import RetailBackend
from ttwill.bench.rejudge import build_review_checklist, rejudge_nl_failures
from ttwill.bench.tasks import load_task_bundle
from ttwill.core.coordinator import ConversationState, Coordinator
from ttwill.core.reply_guards import check_card_amount_conflict
from ttwill.core.subagent import SubAgentRunner
from ttwill.core.tasks import TaskChange
from ttwill.gateway import CallContext, SessionContext, ToolGateway
from ttwill.gateway.skills import SkillCatalog
from ttwill.llm.types import ModelResponse, Usage
from ttwill.tracing import Trace

ROOT = Path(__file__).resolve().parents[2]


def _seed_snapshot() -> dict:
    """构造含三张已送达订单的测试业务快照，用于测试多卡金额合计与单卡冲突。"""
    return {
        "users": {
            "user_a": {
                "user_id": "user_a",
                "name": {"first_name": "明", "last_name": "张"},
                "address": {
                    "address1": "中山路100号",
                    "address2": "101室",
                    "city": "北京市",
                    "country": "中国",
                    "state": "北京市",
                    "zip": "100020",
                },
                "email": "ming.zhang@example.com",
                "payment_methods": {
                    "paypal_1": {"id": "paypal_1", "source": "paypal"},
                    "gc_1": {"id": "gc_1", "source": "gift_card", "balance": 500.0},
                },
                "orders": ["#W1000001"],
            }
        },
        "orders": {
            "#W1000001": {
                "order_id": "#W1000001",
                "user_id": "user_a",
                "address": {
                    "address1": "中山路100号",
                    "address2": "101室",
                    "city": "北京市",
                    "country": "中国",
                    "state": "北京市",
                    "zip": "100020",
                },
                "items": [
                    {
                        "name": "台灯",
                        "product_id": "p1",
                        "item_id": "i1",
                        "price": 1405.60,
                        "options": {"color": "黑色"},
                    }
                ],
                "fulfillments": [{"tracking_id": ["t1"], "item_ids": ["i1"]}],
                "status": "delivered",
                "payment_history": [
                    {
                        "transaction_type": "payment",
                        "amount": 1405.60,
                        "payment_method_id": "paypal_1",
                    }
                ],
            }
        },
        "products": {
            "p1": {
                "name": "台灯",
                "product_id": "p1",
                "variants": {
                    "i1": {
                        "item_id": "i1",
                        "options": {"color": "黑色"},
                        "available": True,
                        "price": 1405.60,
                    }
                },
            }
        },
    }


def _response(text: str = "", calls: list[dict] | None = None) -> ModelResponse:
    """构造单次假模型响应。"""
    message: dict = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = calls
    return ModelResponse(
        message=message,
        usage=Usage(input_tokens=10, output_tokens=5),
        finish_reason="tool_calls" if calls else "stop",
        model="fake-flash",
        raw={},
    )


def _call(call_id: str, name: str, args: dict) -> dict:
    """构造标准工具调用对象。"""
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def _three_return_cards() -> list[dict]:
    """构造三张退货卡片（1405.60 + 2028.11 + 2995.30 = 6429.01）。"""
    return [
        {
            "content": (
                "请确认：申请退货（订单 #W1000001）\n"
                "· 退货商品：台灯 黑色（¥1405.60）\n"
                "· 预计退款：¥1405.60，退至PayPal\n"
                "· 提交后：订单将进入退货申请中"
            )
        },
        {
            "content": (
                "请确认：申请退货（订单 #W1000002）\n"
                "· 退货商品：背包 灰色（¥2028.11）\n"
                "· 预计退款：¥2028.11，退至PayPal\n"
                "· 提交后：订单将进入退货申请中"
            )
        },
        {
            "content": (
                "请确认：申请退货（订单 #W1000003）\n"
                "· 退货商品：笔记本电脑 银色（¥2995.30）\n"
                "· 预计退款：¥2995.30，退至PayPal\n"
                "· 提交后：订单将进入退货申请中"
            )
        },
    ]


def test_card_amount_conflict_detects_wrong_total_and_single() -> None:
    """合计心算差 1 元或单卡操作金额矛盾时命中冲突。"""
    cards = _three_return_cards()
    conflict = check_card_amount_conflict("三笔退货合计预计退款 ¥6428.01，请核对下方卡片。", cards)
    assert conflict is not None
    assert "¥6428.01" in conflict["mentioned"]
    assert conflict["card_total"] == "¥6429.01"

    bold_conflict = check_card_amount_conflict("退款合计：**¥6428.91**，请查收。", cards)
    assert bold_conflict is not None
    assert "¥6428.91" in bold_conflict["mentioned"]

    single_conflict = check_card_amount_conflict(
        "退款金额应为 1500.00 元，卡片显示有误。", [cards[0]]
    )
    assert single_conflict is not None
    assert "¥1500.00" in single_conflict["mentioned"]


def test_card_amount_conflict_allows_matching_total_item_price_and_counts() -> None:
    """正确合计、商品原价、礼品卡余额以及数量词均不误拦。"""
    cards = _three_return_cards()
    assert check_card_amount_conflict("三笔退货合计 ¥6429.01，一共 3 笔，请核对。", cards) is None
    assert check_card_amount_conflict("本单预计退款 1405.60 元，共 1 件商品。", [cards[0]]) is None

    exchange_card = [
        {
            "content": (
                "请确认：申请换货（订单 #W1000001）\n"
                "· 换货商品：台灯 黑色（¥899.00） → 台灯 白色（¥999.00）\n"
                "· 预计差价：需补 ¥100.00，从礼品卡（余额 ¥500.00）支付\n"
                "· 提交后：订单将进入换货申请中"
            )
        }
    ]
    assert (
        check_card_amount_conflict(
            "原商品价格为 899.00 元，新款 999.00 元，预计补差价 ¥100.00，共 1 件。",
            exchange_card,
        )
        is None
    )
    assert check_card_amount_conflict("合计 100.00 元", []) is None


def test_coordinator_blocks_amount_conflict_once_then_allows_and_flags(
    tmp_path: Path, skill_catalog: SkillCatalog
) -> None:
    """#14 首次冲突退回重写；若第二次仍冲突则放行并记录复核标记。"""
    backend = RetailBackend(tmp_path / "business.sqlite")
    backend.initialize(_seed_snapshot())
    trace = Trace(tmp_path / "trace.jsonl", "session-1")
    gateway = ToolGateway(backend, trace, skill_catalog)
    llm = MagicMock()
    llm.trace = trace
    llm.config.models = {"flash": MagicMock()}
    runner = SubAgentRunner(build_registry(skill_catalog), gateway, llm, max_steps=6)
    coordinator = Coordinator(gateway, runner, llm, max_rounds=6)

    session = SessionContext(session_id="s1", user_id="user_a")
    state = ConversationState(session=session)
    ctx = CallContext(session, "coordinator", "inst-1")
    task = state.tasks.apply(
        [
            TaskChange.model_validate(
                {
                    "operation": "add",
                    "capability": "after_sales",
                    "action": "return_delivered_order_items",
                    "order_id": "#W1000001",
                    "instruction": "退货台灯",
                }
            )
        ],
        gateway,
        ctx,
    )
    tid = task[0]["task_id"]
    sub_ctx = CallContext(session, "after_sales", "inst-sub", task_id=tid, revision=1)
    gateway.call(sub_ctx, "load_skill", {"name": "return_delivered_order"})
    op = gateway.call(
        sub_ctx,
        "return_delivered_order_items",
        {"order_id": "#W1000001", "item_ids": ["i1"], "payment_method_id": "paypal_1"},
    )
    state.tasks.tasks[tid].status = "pending_confirm"
    state.tasks.tasks[tid].operation_ids = [op["operation_id"]]

    # Case 1: 第一次写错金额被拦，第二次改对通过
    llm.complete = AsyncMock(
        side_effect=[
            _response(calls=[_call("c1", "reply", {"message": "预计退款 1500.00 元，请核对。"})]),
            _response(calls=[_call("c2", "reply", {"message": "预计退款 1405.60 元，请核对。"})]),
        ]
    )
    out1 = asyncio.run(coordinator.handle_turn(state, "请给我看退货确认"))
    assert "1405.60" in out1["reply"]
    assert out1["rounds"] == 2
    spans1 = [json.loads(line) for line in trace.path.read_text(encoding="utf-8").splitlines()]
    assert any(
        s.get("kind") == "guard" and s.get("name") == "reply_card_amount_conflict" for s in spans1
    )
    assert not any(s.get("kind") == "reply_card_amount_conflict_allowed" for s in spans1)

    # Case 2: 新一轮连续两次冲突 -> 第一次拦、第二次放行并写 reply_card_amount_conflict_allowed
    state.last_display = []
    llm.complete = AsyncMock(
        side_effect=[
            _response(calls=[_call("c3", "reply", {"message": "预计退款 1500.00 元，请核对。"})]),
            _response(calls=[_call("c4", "reply", {"message": "预计退款 1500.00 元，请核对。"})]),
        ]
    )
    out2 = asyncio.run(coordinator.handle_turn(state, "再发一遍卡片"))
    assert "1500.00" in out2["reply"]
    assert out2["rounds"] == 2
    spans2 = [json.loads(line) for line in trace.path.read_text(encoding="utf-8").splitlines()]
    assert any(s.get("kind") == "reply_card_amount_conflict_allowed" for s in spans2)
    backend.close()


def test_coordinator_prompt_contains_f11_rules(tmp_path: Path, skill_catalog: SkillCatalog) -> None:
    """#11 不主动提转人工 与 #14 出卡片前不心算 规则写入协调者系统提示。"""
    backend = RetailBackend(tmp_path / "business.sqlite")
    backend.initialize(_seed_snapshot())
    trace = Trace(tmp_path / "trace-p.jsonl", "session-p")
    gateway = ToolGateway(backend, trace, skill_catalog)
    llm = MagicMock()
    llm.trace = trace
    llm.config.models = {"flash": MagicMock()}
    runner = SubAgentRunner(build_registry(skill_catalog), gateway, llm, max_steps=6)
    coordinator = Coordinator(gateway, runner, llm, max_rounds=6)
    state = ConversationState(session=SessionContext(session_id="sp"))
    prompt = coordinator._messages(state)[0]["content"]
    assert "不要主动把“转人工”列为选项" in prompt
    assert "不要在出卡片前自行心算" in prompt
    assert "verified_refund_summary.total" in prompt
    backend.close()


def test_state_snapshot_computes_verified_refund_summary() -> None:
    """已核验通过的退货与取消退款由代码按整数分精确汇总到 verified_refund_summary。"""
    from ttwill.core.tasks import Task

    state = ConversationState(session=SessionContext(session_id="s-ref", user_id="u1"))
    state.tasks.tasks["t1"] = Task(
        id="t1",
        capability="after_sales",
        action="return_delivered_order_items",
        order_id="#W1",
        instruction="退货1",
        status="done",
        actions=[
            {
                "kind": "commit",
                "result": {
                    "args": {"order_id": "#W1", "item_ids": ["i1"]},
                    "preview": {"items": [{"item_id": "i1", "price": 1405.60}]},
                },
            }
        ],
        facts=[{"verification": {"verified": True}}],
    )
    state.tasks.tasks["t2"] = Task(
        id="t2",
        capability="after_sales",
        action="return_delivered_order_items",
        order_id="#W2",
        instruction="退货2",
        status="done",
        actions=[
            {
                "kind": "commit",
                "result": {
                    "args": {"order_id": "#W2", "item_ids": ["i2", "i3"]},
                    "preview": {
                        "items": [
                            {"item_id": "i2", "price": 674.45},
                            {"item_id": "i3", "price": 1353.66},
                        ]
                    },
                },
            }
        ],
        facts=[{"verification": {"verified": True}}],
    )
    state.tasks.tasks["t3"] = Task(
        id="t3",
        capability="order_service",
        action="cancel_pending_order",
        order_id="#W3",
        instruction="取消3",
        status="done",
        actions=[
            {
                "kind": "commit",
                "result": {
                    "args": {"order_id": "#W3", "reason": "no longer needed"},
                    "preview": {
                        "payment_history": [
                            {"transaction_type": "payment", "amount": 2995.30},
                            {"transaction_type": "refund", "amount": 2995.30},
                        ]
                    },
                },
            }
        ],
        facts=[{"verification": {"verified": True}}],
    )
    # 未核验/待确认任务不计入
    state.tasks.tasks["t4"] = Task(
        id="t4",
        capability="after_sales",
        action="return_delivered_order_items",
        order_id="#W4",
        instruction="未核验",
        status="pending_confirm",
    )
    snap = Coordinator.state_snapshot(state, "一共退多少钱？")
    summary = snap["verified_refund_summary"]
    assert summary["total"] == "¥6429.01"
    assert [item["amount"] for item in summary["items"]] == ["¥1405.60", "¥2028.11", "¥2995.30"]


def test_retail_114_bundle_loads_all_tasks_in_canonical_order() -> None:
    """retail_114 正确合并 retail_50 与 dev_64，共 114 题且按原题编号排序。"""
    bundle = load_task_bundle(ROOT / "data" / "source", ROOT / "data" / "tasks", "retail_114")
    assert len(bundle.tasks) == 114
    ids = [task["id"] for task in bundle.tasks]
    assert len(set(ids)) == 114
    canonical = [int(bundle.metadata[tid]["canonical_task_id"]) for tid in ids]
    assert canonical == list(range(114))
    assert bundle.manifest["subset"] == "retail_114"


def test_rejudge_and_review_checklist_offline(tmp_path: Path) -> None:
    """#16 离线重判只重判失败 NL、按 pro -> flash_thinking 升级、不改官方原分并生成五类复核清单。"""
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        "\n".join(
            [
                'runs_dir = "runs"',
                "[llm]",
                "timeout_seconds = 30.0",
                "max_retries = 2",
                "retry_delay_seconds = 0.5",
                "[models.flash]",
                'model = "deepseek-flash"',
                'base_url = "https://api.deepseek.com"',
                'api_key_env = "TTWILL_API_KEY"',
                "[models.pro]",
                'model = "deepseek-v4-pro"',
                'base_url = "https://api.deepseek.com"',
                'api_key_env = "TTWILL_API_KEY"',
                "[models.pro.parameters]",
                'thinking = { type = "enabled" }',
                "[models.flash_thinking]",
                'model = "deepseek-flash"',
                'base_url = "https://api.deepseek.com"',
                'api_key_env = "TTWILL_API_KEY"',
                "[models.flash_thinking.parameters]",
                'thinking = { type = "enabled" }',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("TTWILL_API_KEY=test-key\n", encoding="utf-8")

    batch_dir = tmp_path / "batch"
    attempt = batch_dir / "attempts" / "001"
    (attempt / "traces").mkdir(parents=True)

    task_obj = {
        "id": "20_zh_identity",
        "user_scenario": {
            "persona": None,
            "instructions": {
                "domain": "retail",
                "reason_for_call": "test",
                "task_instructions": "",
            },
        },
        "evaluation_criteria": {
            "actions": [],
            "nl_assertions": ["Assertion A", "Assertion B"],
        },
    }
    (attempt / "task.json").write_text(json.dumps(task_obj), encoding="utf-8")
    (attempt / "initial_database.json").write_text("{}", encoding="utf-8")
    (attempt / "final_database.json").write_text("{}", encoding="utf-8")
    (attempt / "messages.json").write_text(
        json.dumps(
            [
                {"role": "assistant", "content": "您好"},
                {"role": "user", "content": "user：好的确认 ###STOP###"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (attempt / "traces" / "s1.jsonl").write_text(
        json.dumps(
            {"name": "reply_card_amount_conflict_allowed", "attrs": {"mentioned": ["¥1.00"]}}
        )
        + "\n",
        encoding="utf-8",
    )
    original_report = {
        "task_id": "20_zh_identity",
        "completed": True,
        "termination_reason": "user_stop",
        "db_match": True,
        "task_success": False,
        "reward_info": {
            "reward": 0.0,
            "env_assertions": [],
            "nl_assertions": [
                {"nl_assertion": "Assertion A", "met": True, "justification": "ok"},
                {"nl_assertion": "Assertion B", "met": False, "justification": "flash miss"},
            ],
        },
    }
    (attempt / "report.json").write_text(json.dumps(original_report), encoding="utf-8")
    original_summary = {
        "batch_id": "b1",
        "dataset": "retail_114",
        "completed": 1,
        "task_success_count": 0,
        "results": [
            {
                "task_id": "20_zh_identity",
                "output": "attempts/001",
                "completed": True,
                "task_success": False,
                "db_match": True,
            }
        ],
    }
    (batch_dir / "summary.json").write_text(json.dumps(original_summary), encoding="utf-8")

    calls: list[tuple[str | None, list[str]]] = []

    def fake_evaluator(
        task,
        initial_db,
        final_db,
        messages,
        *,
        termination_reason,
        nl_model=None,
        nl_model_args=None,
    ):
        assertions = list(task.evaluation_criteria.nl_assertions or [])
        calls.append((nl_model, assertions))
        # pro fails -> falls back to flash_thinking -> passes!
        met = nl_model == "openai/deepseek-flash"
        return {
            "reward_info": {
                "nl_assertions": [
                    {"nl_assertion": a, "met": met, "justification": f"{nl_model}:{met}"}
                    for a in assertions
                ]
            }
        }

    rejudge = rejudge_nl_failures(cfg, batch_dir, evaluator=fake_evaluator)
    assert calls == [
        ("openai/deepseek-v4-pro", ["Assertion B"]),
        ("openai/deepseek-flash", ["Assertion B"]),
    ]
    assert rejudge["official_task_success_count"] == 0
    assert rejudge["upgraded_task_success_count"] == 1
    assert rejudge["flipped_to_pass_count"] == 1
    # 官方原分文件未被修改
    assert json.loads((batch_dir / "summary.json").read_text(encoding="utf-8")) == original_summary
    assert json.loads((attempt / "report.json").read_text(encoding="utf-8")) == original_report

    checklist = build_review_checklist(batch_dir, rejudge_report=rejudge)
    assert checklist["flagged_count"] == 1
    reasons = set(checklist["items"][0]["reasons"])
    assert reasons == {
        "db_match_nl_fail",
        "confirm_and_stop_same_message",
        "role_tag_input",
        "known_upstream_bug",
        "amount_conflict_allowed_second_try",
    }
    assert (batch_dir / "review_checklist.md").exists()
