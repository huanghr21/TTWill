"""第 8 步基线（A / C / D − 确认）与开放网关的离线回归测试。"""

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest

from ttwill.agents.retail import build_registry
from ttwill.backend import BusinessError, RetailBackend
from ttwill.baselines import VALID_GROUPS, validate_group
from ttwill.baselines.group_a import GroupARuntime
from ttwill.baselines.group_c import SingleAgentTaskCoordinator
from ttwill.baselines.group_d_no_confirm import NoConfirmCoordinator
from ttwill.baselines.open_gateway import OpenToolGateway
from ttwill.bootstrap import load_demo_config, load_skills
from ttwill.core.context import STATE_NOTICE, ContextCompiler
from ttwill.core.coordinator import HANDOFF_SUFFIX
from ttwill.core.runtime import PersistentRuntime
from ttwill.core.subagent import SubAgentRunner
from ttwill.gateway import SessionContext, ToolGateway
from ttwill.llm import FakeModel, LLMClient
from ttwill.persistence import Archive
from ttwill.persistence.checkpoints import open_checkpointer
from ttwill.tracing import Trace

ROOT = Path(__file__).resolve().parents[2]


def _seed_pending_order() -> dict:
    """构造含一张待发货订单的迷你业务快照，覆盖取消与修改地址场景。"""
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
                        "price": 199.0,
                        "options": {"color": "黑色"},
                    }
                ],
                "fulfillments": [],
                "status": "pending",
                "payment_history": [
                    {
                        "transaction_type": "payment",
                        "amount": 199.0,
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
                        "price": 199.0,
                    },
                    "i2": {
                        "item_id": "i2",
                        "options": {"color": "白色"},
                        "available": True,
                        "price": 199.0,
                    },
                },
            }
        },
    }


def _tool_reply(calls: list[tuple[str, dict]], content: str = "") -> dict:
    """构造带一次或多次工具调用的假模型响应。"""
    return {
        "model": "fake-demo",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": f"call_{idx}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                        for idx, (name, args) in enumerate(calls, start=1)
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 30},
    }


def _text_reply(content: str) -> dict:
    """构造纯文本假模型响应。"""
    return {
        "model": "fake-demo",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 80, "completion_tokens": 20},
    }


def test_policy_confirmation_clause_by_group() -> None:
    """A 组与 D − 确认保留确认政策原文；C 组与 D 组按代码确认排除该条款。"""
    clause = "Before taking any action that updates the database"
    keep = load_skills(ROOT, exclude_confirmation=False)
    drop = load_skills(ROOT, exclude_confirmation=True)
    assert clause in keep.common_policy
    assert clause in keep.full_policy
    assert clause not in drop.common_policy
    assert clause not in drop.full_policy
    assert len(keep.catalog("single_agent")) == 7


def test_validate_group_accepts_defined_and_rejects_unknown() -> None:
    """组别校验只允许 A / C / D / D_no_confirm。"""
    for group in VALID_GROUPS:
        assert validate_group(group) == group
    with pytest.raises(ValueError, match="未知实验组别"):
        validate_group("B_invalid")


def test_open_gateway_enforces_skill_gate_and_commits(tmp_path: Path) -> None:
    """开放网关保留 Skill 门控，并在准备后允许显式 commit_operation 提交。"""
    backend = RetailBackend(tmp_path / "business.sqlite")
    backend.initialize(_seed_pending_order())
    try:
        trace = Trace(tmp_path / "run", "sess-1")
        skills = load_skills(ROOT, exclude_confirmation=False)
        gateway = ToolGateway(backend, trace, skills)
        open_gw = OpenToolGateway(gateway)
        session = SessionContext("sess-1")

        # 验证身份
        user_id = open_gw.call(
            session, "inst-1", "find_user_id_by_email", {"email": "ming.zhang@example.com"}
        )
        assert user_id == "user_a"

        # 未加载 Skill 不能准备写操作
        with pytest.raises(BusinessError, match="须先加载 Skill"):
            open_gw.call(
                session,
                "inst-1",
                "cancel_pending_order",
                {"order_id": "#W1000001", "reason": "no longer needed"},
            )

        # 加载 Skill -> 准备 -> 提交
        open_gw.call(session, "inst-1", "load_skill", {"name": "cancel_pending_order"})
        prepared = open_gw.call(
            session,
            "inst-1",
            "cancel_pending_order",
            {"order_id": "#W1000001", "reason": "no longer needed"},
        )
        assert prepared["status"] == "prepared"
        assert "summary" in prepared

        committed = open_gw.call(
            session, "inst-1", "commit_operation", {"operation_id": prepared["operation_id"]}
        )
        assert committed["status"] == "committed"
        assert backend.export_snapshot()["orders"]["#W1000001"]["status"] == "cancelled"
    finally:
        backend.close()


def test_group_a_full_two_turn_cancel_and_handoff(tmp_path: Path) -> None:
    """A 组单 Agent 完整走通：查身份→加载 Skill→准备→询问用户→确认后提交。"""
    backend = RetailBackend(tmp_path / "business.sqlite")
    backend.initialize(_seed_pending_order())
    config = load_demo_config(ROOT / "config.toml")
    trace = Trace(tmp_path / "run", "sess-a")
    skills = load_skills(ROOT, exclude_confirmation=False)
    gateway = ToolGateway(backend, trace, skills)

    async def scenario() -> None:
        # 先跑通两轮取消，捕获动态生成的 operation_id 交给第二轮提交
        prepared_ids: list[str] = []

        class DynamicFake(FakeModel):
            async def send(self, model, request, timeout_seconds):
                # 从最近 tool 结果中提取 operation_id，填入后续 commit_operation
                for msg in reversed(request["messages"]):
                    if msg.get("role") == "tool":
                        try:
                            data = json.loads(msg["content"])
                        except json.JSONDecodeError:
                            continue
                        if isinstance(data, dict) and "operation_id" in data:
                            if data["operation_id"] not in prepared_ids:
                                prepared_ids.append(data["operation_id"])
                resp = await super().send(model, request, timeout_seconds)
                for call in resp["choices"][0]["message"].get("tool_calls") or []:
                    if call["function"]["name"] == "commit_operation":
                        call["function"]["arguments"] = json.dumps(
                            {"operation_id": prepared_ids[-1]}
                        )
                return resp

        fake = DynamicFake(
            [
                _tool_reply(
                    [("find_user_id_by_email", {"email": "ming.zhang@example.com"})],
                ),
                _tool_reply(
                    [
                        ("get_order_details", {"order_id": "#W1000001"}),
                        ("load_skill", {"name": "cancel_pending_order"}),
                    ]
                ),
                _tool_reply(
                    [
                        (
                            "cancel_pending_order",
                            {"order_id": "#W1000001", "reason": "no longer needed"},
                        )
                    ]
                ),
                _text_reply("将取消订单 #W1000001（退款 199 元），请确认是否提交？"),
                _tool_reply([("commit_operation", {"operation_id": "PLACEHOLDER"})]),
                _text_reply("已为您提交取消订单 #W1000001。"),
                _tool_reply(
                    [
                        (
                            "transfer_to_human_agents",
                            {"summary": "用户要求人工", "message": "正在为您转接人工客服。"},
                        )
                    ]
                ),
            ]
        )
        llm = LLMClient(config, trace, fake)
        runtime = GroupARuntime(gateway, llm, thread_id="thread-a")

        r1 = await runtime.receive_message(
            "邮箱 ming.zhang@example.com，帮我取消 #W1000001，不需要了"
        )
        assert "请确认" in r1["reply"]
        assert backend.export_snapshot()["orders"]["#W1000001"]["status"] == "pending"

        r2 = await runtime.receive_message("确认")
        assert "已为您提交" in r2["reply"]
        assert backend.export_snapshot()["orders"]["#W1000001"]["status"] == "cancelled"

        r3 = await runtime.receive_message("帮我转人工")
        assert HANDOFF_SUFFIX in r3["reply"]
        assert r3["transferred"] is True

    try:
        asyncio.run(scenario())
    finally:
        backend.close()


def test_group_c_single_agent_task_state_card_confirm_and_verify(tmp_path: Path) -> None:
    """C 组单 Agent 走通任务状态→直接准备→代码卡片→确认判定→代码提交与核验。"""
    backend = RetailBackend(tmp_path / "business.sqlite")
    backend.initialize(_seed_pending_order())
    config = replace(load_demo_config(ROOT / "config.toml"))
    trace = Trace(tmp_path / "run", "sess-c")
    skills = load_skills(ROOT, exclude_confirmation=True)
    gateway = ToolGateway(backend, trace, skills)

    async def scenario() -> None:
        task_ids: list[str] = []
        op_ids: list[str] = []

        class DynamicFake(FakeModel):
            async def send(self, model, request, timeout_seconds):
                for msg in reversed(request["messages"]):
                    if msg.get("role") == "tool":
                        try:
                            data = json.loads(msg["content"])
                        except json.JSONDecodeError:
                            continue
                        if isinstance(data, list) and data and isinstance(data[0], dict):
                            if "task_id" in data[0]:
                                task_ids.append(data[0]["task_id"])
                        elif isinstance(data, dict) and "operation_id" in data:
                            if data["operation_id"] not in op_ids:
                                op_ids.append(data["operation_id"])
                resp = await super().send(model, request, timeout_seconds)
                content = resp["choices"][0]["message"].get("content") or ""
                if "OP_PLACEHOLDER" in content:
                    resp["choices"][0]["message"]["content"] = content.replace(
                        "OP_PLACEHOLDER", op_ids[-1]
                    )
                for call in resp["choices"][0]["message"].get("tool_calls") or []:
                    if call["function"]["name"] == "cancel_pending_order":
                        args = json.loads(call["function"]["arguments"])
                        args["task_id"] = task_ids[-1]
                        call["function"]["arguments"] = json.dumps(args, ensure_ascii=False)
                return resp

        fake = DynamicFake(
            [
                _tool_reply([("find_user_id_by_email", {"email": "ming.zhang@example.com"})]),
                _tool_reply(
                    [
                        (
                            "update_tasks",
                            {
                                "changes": [
                                    {
                                        "operation": "add",
                                        "capability": "single_agent",
                                        "action": "cancel_pending_order",
                                        "order_id": "#W1000001",
                                        "instruction": "取消订单 #W1000001，原因不再需要",
                                    }
                                ]
                            },
                        )
                    ]
                ),
                _tool_reply([("load_skill", {"name": "cancel_pending_order"})]),
                _tool_reply(
                    [
                        (
                            "cancel_pending_order",
                            {
                                "task_id": "PLACEHOLDER",
                                "order_id": "#W1000001",
                                "reason": "no longer needed",
                            },
                        )
                    ]
                ),
                _tool_reply([("reply", {"message": "已为您准备好取消订单 #W1000001。"})]),
                # 第二轮：用户回复“确认” -> complete_plan -> 独立确认判定器 -> 提交核验 -> 回复
                _tool_reply([("complete_plan", {})]),
                _text_reply(
                    json.dumps(
                        [
                            {
                                "operation_id": "OP_PLACEHOLDER",
                                "decision": "confirm",
                                "reason": "用户明确回复确认",
                            }
                        ],
                        ensure_ascii=False,
                    )
                ),
                _tool_reply([("reply", {"message": "订单 #W1000001 已取消并核验完成。"})]),
            ]
        )
        llm = LLMClient(config, trace, fake)
        coordinator = SingleAgentTaskCoordinator(gateway, llm, max_rounds=16)
        with Archive(tmp_path / "archive.sqlite") as archive:
            compiler = ContextCompiler(archive, llm, max_chars=64000, recent_turns=4)
            async with open_checkpointer(tmp_path / "checkpoints.sqlite") as saver:
                runtime = PersistentRuntime(
                    coordinator, saver, archive, thread_id="thread-c", compiler=compiler
                )
                r1 = await runtime.receive_message(
                    "邮箱 ming.zhang@example.com，帮我取消 #W1000001，不需要了"
                )
                assert len(r1["displayed"]) == 1
                assert "请确认以上操作" in r1["reply"]
                assert backend.export_snapshot()["orders"]["#W1000001"]["status"] == "pending"

                r2 = await runtime.receive_message("确认")
                assert backend.export_snapshot()["orders"]["#W1000001"]["status"] == "cancelled", (
                    f"r2={r2}"
                )
                assert r2["tasks"][0]["status"] == "done"
                assert "已取消并核验完成" in r2["reply"]

    try:
        asyncio.run(scenario())
    finally:
        backend.close()


def test_group_d_no_confirm_dispatches_subagent_and_coordinator_commits(tmp_path: Path) -> None:
    """D − 确认走通：协调者分派子 Agent 准备→无代码卡片→协调者自调 commit_operation 并触发核验。"""
    backend = RetailBackend(tmp_path / "business.sqlite")
    backend.initialize(_seed_pending_order())
    config = load_demo_config(ROOT / "config.toml")
    trace = Trace(tmp_path / "run", "sess-dnc")
    skills = load_skills(ROOT, exclude_confirmation=False)
    gateway = ToolGateway(backend, trace, skills)

    async def scenario() -> None:
        task_ids: list[str] = []
        op_ids: list[str] = []

        class DynamicFake(FakeModel):
            async def send(self, model, request, timeout_seconds):
                for msg in request["messages"]:
                    content = msg.get("content") or ""
                    if msg.get("role") == "system" and content.startswith(STATE_NOTICE):
                        snapshot = json.loads(content[len(STATE_NOTICE) :])
                        for op in snapshot.get("pending_operations", []):
                            if op["operation_id"] not in op_ids:
                                op_ids.append(op["operation_id"])
                    if msg.get("role") == "tool":
                        try:
                            data = json.loads(msg["content"])
                        except json.JSONDecodeError:
                            continue
                        if isinstance(data, list) and data and isinstance(data[0], dict):
                            if "task_id" in data[0]:
                                task_ids.append(data[0]["task_id"])
                resp = await super().send(model, request, timeout_seconds)
                for call in resp["choices"][0]["message"].get("tool_calls") or []:
                    name = call["function"]["name"]
                    if name == "dispatch_tasks":
                        call["function"]["arguments"] = json.dumps({"task_ids": [task_ids[-1]]})
                    elif name == "commit_operation":
                        call["function"]["arguments"] = json.dumps({"operation_id": op_ids[-1]})
                return resp

        fake = DynamicFake(
            [
                # 协调者：查身份
                _tool_reply([("find_user_id_by_email", {"email": "ming.zhang@example.com"})]),
                # 协调者：建任务
                _tool_reply(
                    [
                        (
                            "update_tasks",
                            {
                                "changes": [
                                    {
                                        "operation": "add",
                                        "capability": "order_service",
                                        "action": "cancel_pending_order",
                                        "order_id": "#W1000001",
                                        "instruction": "取消订单 #W1000001，原因不再需要",
                                    }
                                ]
                            },
                        )
                    ]
                ),
                # 协调者：分派子 Agent
                _tool_reply([("dispatch_tasks", {"task_ids": ["PLACEHOLDER"]})]),
                # 子 Agent：加载 Skill -> 准备 -> finish
                _tool_reply([("load_skill", {"name": "cancel_pending_order"})]),
                _tool_reply(
                    [
                        (
                            "cancel_pending_order",
                            {"order_id": "#W1000001", "reason": "no longer needed"},
                        )
                    ]
                ),
                _tool_reply([("finish", {"missing": [], "note": "已准备取消订单 #W1000001"})]),
                # 协调者：文本向用户核对详情（无代码卡片）
                _tool_reply(
                    [("reply", {"message": "将取消订单 #W1000001，退款 199 元，确认是否提交？"})]
                ),
                # 第二轮：用户回复“确认” -> 协调者自己调用 commit_operation -> 回复完成
                _tool_reply([("commit_operation", {"operation_id": "PLACEHOLDER"})]),
                _tool_reply([("reply", {"message": "订单 #W1000001 已取消，退款 ¥199.00。"})]),
            ]
        )
        llm = LLMClient(config, trace, fake)
        child = SubAgentRunner(build_registry(skills), gateway, llm, max_steps=12)
        coordinator = NoConfirmCoordinator(gateway, child, llm, max_rounds=8)
        with Archive(tmp_path / "archive.sqlite") as archive:
            compiler = ContextCompiler(archive, llm, max_chars=64000, recent_turns=4)
            async with open_checkpointer(tmp_path / "checkpoints.sqlite") as saver:
                runtime = PersistentRuntime(
                    coordinator, saver, archive, thread_id="thread-dnc", compiler=compiler
                )
                r1 = await runtime.receive_message(
                    "邮箱 ming.zhang@example.com，帮我取消 #W1000001，不需要了"
                )
                # D − 确认不附加代码确认卡片
                assert r1["displayed"] == []
                assert "请确认以上操作" not in r1["reply"]
                assert op_ids, "权威状态应向协调者暴露 pending_operations"
                assert backend.export_snapshot()["orders"]["#W1000001"]["status"] == "pending"

                r2 = await runtime.receive_message("确认")
                assert backend.export_snapshot()["orders"]["#W1000001"]["status"] == "cancelled", (
                    f"r2={r2}"
                )
                assert r2["tasks"][0]["status"] == "done"
                assert "已取消" in r2["reply"]

    try:
        asyncio.run(scenario())
    finally:
        backend.close()


def test_group_c_enforces_order_serialization_guard(tmp_path: Path) -> None:
    """C 组保留同单先后顺序护栏：待发货改地址未完成前拒绝准备改商品。"""
    backend = RetailBackend(tmp_path / "business.sqlite")
    backend.initialize(_seed_pending_order())
    config = load_demo_config(ROOT / "config.toml")
    trace = Trace(tmp_path / "run", "sess-c-order")
    skills = load_skills(ROOT, exclude_confirmation=True)
    gateway = ToolGateway(backend, trace, skills)

    async def scenario() -> None:
        items_task_id: list[str] = []

        class DynamicFake(FakeModel):
            async def send(self, model, request, timeout_seconds):
                for msg in reversed(request["messages"]):
                    if msg.get("role") == "tool":
                        try:
                            data = json.loads(msg["content"])
                        except json.JSONDecodeError:
                            continue
                        if isinstance(data, list) and len(data) == 2:
                            items_task_id.append(data[1]["task_id"])
                resp = await super().send(model, request, timeout_seconds)
                for call in resp["choices"][0]["message"].get("tool_calls") or []:
                    if call["function"]["name"] == "modify_pending_order_items":
                        args = json.loads(call["function"]["arguments"])
                        args["task_id"] = items_task_id[-1]
                        call["function"]["arguments"] = json.dumps(args, ensure_ascii=False)
                return resp

        fake = DynamicFake(
            [
                _tool_reply([("find_user_id_by_email", {"email": "ming.zhang@example.com"})]),
                _tool_reply(
                    [
                        (
                            "update_tasks",
                            {
                                "changes": [
                                    {
                                        "operation": "add",
                                        "capability": "single_agent",
                                        "action": "modify_pending_order_address",
                                        "order_id": "#W1000001",
                                        "instruction": "修改收货地址",
                                        "missing": ["新地址"],
                                    },
                                    {
                                        "operation": "add",
                                        "capability": "single_agent",
                                        "action": "modify_pending_order_items",
                                        "order_id": "#W1000001",
                                        "instruction": "换成白色台灯 i2",
                                    },
                                ]
                            },
                        )
                    ]
                ),
                _tool_reply([("load_skill", {"name": "modify_pending_order_items"})]),
                # 试图跳过未完成的改地址直接准备改商品 -> 应被 order_serialization 拦截
                _tool_reply(
                    [
                        (
                            "modify_pending_order_items",
                            {
                                "task_id": "PLACEHOLDER",
                                "order_id": "#W1000001",
                                "item_ids": ["i1"],
                                "new_item_ids": ["i2"],
                                "payment_method_id": "paypal_1",
                            },
                        )
                    ]
                ),
                # 更新改商品任务标缺新地址或直接等待，先结束本轮验证拦截已记录
                _tool_reply(
                    [
                        (
                            "update_tasks",
                            {
                                "changes": [
                                    {
                                        "operation": "cancel",
                                        "task_id": "ITEMS_PLACEHOLDER",
                                        "reason": "等地址先改完再处理",
                                    }
                                ]
                            },
                        )
                    ]
                ),
                _tool_reply([("reply", {"message": "请提供新的收货地址，我们先修改地址。"})]),
            ]
        )

        # 覆盖 update_tasks 里的 ITEMS_PLACEHOLDER
        orig_send = fake.send

        async def patched_send(model, request, timeout_seconds):
            resp = await orig_send(model, request, timeout_seconds)
            for call in resp["choices"][0]["message"].get("tool_calls") or []:
                if call["function"]["name"] == "update_tasks":
                    raw = call["function"]["arguments"]
                    if "ITEMS_PLACEHOLDER" in raw:
                        call["function"]["arguments"] = raw.replace(
                            "ITEMS_PLACEHOLDER", items_task_id[-1]
                        )
            return resp

        fake.send = patched_send  # type: ignore[method-assign]
        llm = LLMClient(config, trace, fake)
        coordinator = SingleAgentTaskCoordinator(gateway, llm, max_rounds=12)
        with Archive(tmp_path / "archive.sqlite") as archive:
            compiler = ContextCompiler(archive, llm, max_chars=64000, recent_turns=4)
            async with open_checkpointer(tmp_path / "checkpoints.sqlite") as saver:
                runtime = PersistentRuntime(
                    coordinator, saver, archive, thread_id="thread-c-order", compiler=compiler
                )
                r1 = await runtime.receive_message(
                    "邮箱 ming.zhang@example.com，#W1000001 要改地址并且换白色"
                )
                assert "新" in r1["reply"]
        events = [
            json.loads(line)
            for line in trace.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert any(
            ev.get("kind") == "guard"
            and ev.get("name") == "order_serialization"
            and ev.get("status") == "blocked"
            for ev in events
        )

    try:
        asyncio.run(scenario())
    finally:
        backend.close()
