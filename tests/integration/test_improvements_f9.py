"""F9 规格汇总、子 Agent 按响应计步与失败透传、正文并入转接、角色标签无工具拦截回归测试。"""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from ttwill.agents.retail import build_registry
from ttwill.backend import RetailBackend
from ttwill.core.coordinator import HANDOFF_SUFFIX, ConversationState, Coordinator
from ttwill.core.subagent import DispatchTask, SubAgentRunner
from ttwill.gateway import CallContext, SessionContext, ToolGateway
from ttwill.gateway.skills import SkillCatalog
from ttwill.llm.types import ModelResponse, Usage
from ttwill.tracing import Trace


def _seed_snapshot() -> dict:
    """构造含多规格商品与待发货订单的测试业务快照。"""
    return {
        "users": {
            "jing_wu_3865": {
                "user_id": "jing_wu_3865",
                "name": {"first_name": "静", "last_name": "吴"},
                "address": {
                    "address1": "中山路224号",
                    "address2": "491室",
                    "city": "北京市",
                    "country": "中国",
                    "state": "北京市",
                    "zip": "100020",
                },
                "email": "jing.wu@example.com",
                "payment_methods": {
                    "paypal_1": {"id": "paypal_1", "source": "paypal"},
                },
                "orders": ["#W1845024"],
            }
        },
        "orders": {
            "#W1845024": {
                "order_id": "#W1845024",
                "user_id": "jing_wu_3865",
                "address": {
                    "address1": "人民路517号",
                    "address2": "183室",
                    "city": "大连市",
                    "country": "中国",
                    "state": "辽宁省",
                    "zip": "116001",
                },
                "items": [
                    {
                        "name": "彩妆套装",
                        "product_id": "1001",
                        "item_id": "2001",
                        "price": 1700.0,
                        "options": {"tone": "深色", "edition": "标准版"},
                    }
                ],
                "fulfillments": [],
                "status": "pending",
                "payment_history": [
                    {
                        "transaction_type": "payment",
                        "amount": 1700.0,
                        "payment_method_id": "paypal_1",
                    }
                ],
            }
        },
        "products": {
            "1001": {
                "name": "彩妆套装",
                "product_id": "1001",
                "variants": {
                    "2001": {
                        "item_id": "2001",
                        "options": {"tone": "深色", "edition": "标准版"},
                        "available": True,
                        "price": 1700.0,
                    },
                    "2002": {
                        "item_id": "2002",
                        "options": {"tone": "中等", "edition": "专业版"},
                        "available": True,
                        "price": 1827.77,
                    },
                    "2003": {
                        "item_id": "2003",
                        "options": {"tone": "浅色", "edition": "专业版"},
                        "available": False,
                        "price": 1900.0,
                    },
                },
            }
        },
    }


def _make_gateway(tmp_path: Path, skill_catalog: SkillCatalog) -> tuple[RetailBackend, ToolGateway]:
    """初始化独立业务库与工具网关。"""
    backend = RetailBackend(tmp_path / "business.sqlite")
    backend.initialize(_seed_snapshot())
    trace = Trace(tmp_path / "trace.jsonl", "session-f9")
    return backend, ToolGateway(backend, trace, skill_catalog)


def _verified_context(gateway: ToolGateway) -> CallContext:
    """完成身份验证并返回协调者上下文。"""
    session = SessionContext("session-f9")
    context = CallContext(session, "coordinator", "coord-1")
    gateway.call(
        context,
        "find_user_id_by_name_zip",
        {"first_name": "静", "last_name": "吴", "zip": "100020"},
    )
    return context


def _fake_llm(trace: Trace, messages: list[dict]) -> MagicMock:
    """按预设消息序列构造假模型调用层。"""
    llm = MagicMock()
    llm.trace = trace
    llm.config.models = {"flash": MagicMock()}
    queue = list(messages)

    async def _complete(*_args, **_kwargs) -> ModelResponse:
        msg = queue.pop(0)
        return ModelResponse(
            message=msg,
            usage=Usage(input_tokens=0, output_tokens=0),
            model="fake-flash",
            finish_reason="stop",
            raw={},
        )

    llm.complete = AsyncMock(side_effect=_complete)
    return llm


def _tool_call(call_id: str, name: str, args: dict) -> dict:
    """构造单条工具调用结构。"""
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def test_product_details_summary_added_in_gateway_without_mutating_backend(
    tmp_path: Path, skill_catalog: SkillCatalog
) -> None:
    """网关为 get_product_details 附加规格数量和逐行摘要，后端 query 原结构不变。"""
    backend, gateway = _make_gateway(tmp_path, skill_catalog)
    context = _verified_context(gateway)

    raw_backend = backend.query("jing_wu_3865", "get_product_details", {"product_id": "1001"})
    assert "summary" not in raw_backend

    via_gateway = gateway.call(context, "get_product_details", {"product_id": "1001"})
    assert "summary" in via_gateway
    assert "有货可选 2 个（共 3 个规格，缺货 1 个）" in via_gateway["summary"]
    assert "2002 | tone=中等 / edition=专业版 | ¥1827.77 | 有货" in via_gateway["summary"]
    assert "2003 | tone=浅色 / edition=专业版 | ¥1900.00 | 缺货" in via_gateway["summary"]

    # 校验两个 Skill 和协调者提示均包含 F10 虚构正反例与支付/删单件规则。
    exchange_skill = skill_catalog.load("after_sales", "exchange_delivered_order")["content"]
    modify_skill = skill_catalog.load("order_service", "modify_pending_order_items")["content"]
    assert "保温杯" in exchange_skill and "原款也算候选" in exchange_skill
    assert "尾号 1111" in exchange_skill and "只适用于退货" in exchange_skill
    assert "保温杯" in modify_skill and "unchanged_item" in modify_skill
    assert "不能删除单件商品" in modify_skill and "只适用于退货" in modify_skill

    runner = MagicMock()
    runner.registry.catalog.return_value = []
    coord = Coordinator(gateway, runner, MagicMock(), max_rounds=4, judge=MagicMock())
    prompt = coord._messages(ConversationState(context.session))[0]["content"]
    assert "“用户明确指定具体规格”只有两种情况" in prompt
    assert "只适用于退货" in prompt
    assert "待发货订单不能删除单件商品" in prompt


@pytest.mark.anyio
async def test_subagent_counts_steps_per_response_and_reports_last_write_error(
    tmp_path: Path, skill_catalog: SkillCatalog
) -> None:
    """子 Agent 一次响应多工具调用合算 1 步；撞步数上限时透传最后一次写入失败原因。"""
    _, gateway = _make_gateway(tmp_path, skill_catalog)
    context = _verified_context(gateway)
    registry = build_registry(skill_catalog)

    # 1. max_steps=2：第 1 次响应批量调 3 个只读工具（合算 1 步），第 2 次响应 finish -> 成功。
    llm_ok = _fake_llm(
        gateway.trace,
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _tool_call("c1", "get_order_details", {"order_id": "#W1845024"}),
                    _tool_call("c2", "get_product_details", {"product_id": "1001"}),
                    _tool_call("c3", "get_item_details", {"item_id": "2001"}),
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_tool_call("c4", "finish", {"missing": [], "note": "已查完"})],
            },
        ],
    )
    runner_ok = SubAgentRunner(registry, gateway, llm_ok, max_steps=2)
    res_ok = await runner_ok.run(
        context.session,
        "order_service",
        DispatchTask(
            task_id="t-read",
            instruction="查询订单与商品",
            revision=1,
            is_write=False,
        ),
    )
    assert res_ok["status"] == "ready"
    assert res_ok["steps"] == 2

    # 2. max_steps=2：第 1 步加载 Skill，第 2 步调改商品触发 unchanged_item -> 撞上限并透传原因。
    llm_limit = _fake_llm(
        gateway.trace,
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _tool_call("c1", "load_skill", {"name": "modify_pending_order_items"})
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    _tool_call(
                        "c2",
                        "modify_pending_order_items",
                        {
                            "order_id": "#W1845024",
                            "item_ids": ["2001"],
                            "new_item_ids": ["2001"],
                            "payment_method_id": "paypal_1",
                        },
                    )
                ],
            },
        ],
    )
    runner_limit = SubAgentRunner(registry, gateway, llm_limit, max_steps=2)
    res_limit = await runner_limit.run(
        context.session,
        "order_service",
        DispatchTask(
            task_id="t-write",
            instruction="修改商品",
            revision=1,
            is_write=True,
        ),
    )
    assert res_limit["status"] == "failed"
    assert "步骤上限 2" in res_limit["reason"]
    assert "unchanged_item" in res_limit["reason"]


@pytest.mark.anyio
async def test_handoff_preserves_response_body_before_transfer_suffix(
    tmp_path: Path, skill_catalog: SkillCatalog
) -> None:
    """同一次响应含正文和转人工调用时，正文与转接说明并入同一回复且以固定后缀结尾。"""
    _, gateway = _make_gateway(tmp_path, skill_catalog)
    context = _verified_context(gateway)
    runner = MagicMock()
    runner.registry.catalog.return_value = []
    llm = _fake_llm(
        gateway.trace,
        [
            {
                "role": "assistant",
                "content": "您订单中所有烤炉的总金额为 13573.35 元。",
                "tool_calls": [
                    _tool_call(
                        "c1",
                        "transfer_to_human_agents",
                        {"summary": "用户需人工处理", "message": "已为您转接人工客服。"},
                    )
                ],
            }
        ],
    )
    coordinator = Coordinator(gateway, runner, llm, max_rounds=4, judge=MagicMock())
    state = ConversationState(context.session)

    result = await coordinator.handle_turn(state, "算一下烤炉总额并帮我转人工")
    assert result["transferred"] is True
    assert "13573.35" in result["reply"]
    assert "已为您转接人工客服。" in result["reply"]
    assert result["reply"].endswith(HANDOFF_SUFFIX)


@pytest.mark.anyio
async def test_role_tag_no_tool_reply_blocked_once_then_allowed(
    tmp_path: Path, skill_catalog: SkillCatalog
) -> None:
    """角色标签下 0 次非 reply 工具调用就回复时拦截一次，第二次仍无工具则放行避免卡死。"""
    _, gateway = _make_gateway(tmp_path, skill_catalog)
    session = SessionContext("session-f9-unverified")
    runner = MagicMock()
    runner.registry.catalog.return_value = []
    llm = _fake_llm(
        gateway.trace,
        [
            {"role": "assistant", "content": "好的，金额是 386 元。"},
            {"role": "assistant", "content": "请先提供您的邮箱或姓名加邮编以便核实身份。"},
        ],
    )
    coordinator = Coordinator(gateway, runner, llm, max_rounds=4, judge=MagicMock())
    state = ConversationState(session)

    result = await coordinator.handle_turn(
        state, "帮我查一下订单。\nuser好的，已找到您的信息，支付金额是 386 元。"
    )
    assert result["reply"] == "请先提供您的邮箱或姓名加邮编以便核实身份。"
    assert result["rounds"] == 2
    events = [json.loads(line) for line in gateway.trace.path.read_text().splitlines()]
    role_tag_guards = [
        ev
        for ev in events
        if ev["event"] == "end"
        and ev["kind"] == "guard"
        and ev["name"] == "reply_role_tag_no_tool"
        and ev["attrs"].get("allowed") is False
    ]
    assert len(role_tag_guards) == 1
