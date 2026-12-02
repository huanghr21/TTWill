"""验证导购下单的两阶段确认、卡片生成、核验与下单后售后闭环。"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ttwill.agents.retail import build_registry
from ttwill.backend import BusinessError, RetailBackend
from ttwill.config import AppConfig, LLMConfig, ModelConfig
from ttwill.core.coordinator import ConversationState, Coordinator
from ttwill.core.subagent import SubAgentRunner
from ttwill.core.tasks import TaskChange, TaskStore
from ttwill.gateway import CallContext, SessionContext, ToolGateway
from ttwill.gateway.skills import SkillCatalog
from ttwill.llm import FakeModel, LLMClient
from ttwill.tracing import Trace


@pytest.fixture
def shopping_gateway(
    tmp_path: Path, seed_snapshot: dict, skill_catalog: SkillCatalog
) -> tuple[ToolGateway, RetailBackend, CallContext]:
    """构建已验证用户 u1 的业务库与网关上下文。"""
    backend = RetailBackend(tmp_path / "shopping.sqlite")
    backend.initialize(seed_snapshot)
    gateway = ToolGateway(backend, Trace(tmp_path / "trace", "shopping"), skill_catalog)
    context = CallContext(SessionContext("shopping"), "coordinator", "coordinator")
    gateway.call(context, "find_user_id_by_email", {"email": "u1@example.com"})
    yield gateway, backend, context
    backend.close()


def test_create_order_requires_skill_and_two_phase_commit_and_verify(
    shopping_gateway: tuple[ToolGateway, RetailBackend, CallContext],
) -> None:
    """create_order 须经 shopping_guide 加载 Skill 准备、出确认卡片、提交并核验。"""
    gateway, backend, coord_ctx = shopping_gateway
    store = TaskStore()
    store.apply(
        [
            TaskChange.model_validate(
                {
                    "operation": "add",
                    "capability": "shopping_guide",
                    "action": "create_order",
                    "instruction": "购买规格 a 和 x，用礼品卡支付并寄到默认地址",
                }
            )
        ],
        gateway,
        coord_ctx,
    )
    task = next(iter(store.tasks.values()))
    assert task.order_id is None

    guide_ctx = replace(
        coord_ctx,
        capability="shopping_guide",
        instance_id="guide-1",
        task_id=task.id,
        revision=task.revision,
    )
    args = {
        "item_ids": ["a", "x"],
        "payment_method_id": "gift",
        "address1": "原地址",
        "address2": "",
        "city": "上海",
        "state": "上海",
        "country": "中国",
        "zip": "200000",
    }
    # 未加载 Skill 前拒绝准备。
    with pytest.raises(BusinessError) as blocked:
        gateway.call(guide_ctx, "create_order", args)
    assert blocked.value.code == "skill_required"

    # 加载 create_order Skill 后准备订单，不扣款也不入库。
    gateway.call(guide_ctx, "load_skill", {"name": "create_order"})
    prepared = gateway.call(guide_ctx, "create_order", args)
    assert prepared["status"] == "prepared"
    new_order_id = prepared["preview"]["order_id"]
    assert new_order_id.startswith("#W") and len(new_order_id) == 9
    assert (
        backend.query("u1", "get_user_details", {"user_id": "u1"})["payment_methods"]["gift"][
            "balance"
        ]
        == 300.0
    )

    # 生成确认卡片，核对可读金额、商品与地址。
    card = gateway.operation_content(guide_ctx, prepared)
    assert "创建新订单" in card
    assert new_order_id in card
    assert "¥60.00" in card
    assert "礼品卡" in card
    assert "原地址" in card

    # 代码提交 + 执行后核验。
    committed = gateway.commit(guide_ctx, prepared["operation_id"], prepared["args"])
    assert committed["status"] == "committed"
    verified = gateway.verify_operation(guide_ctx, prepared["operation_id"])
    assert verified["verified"] is True
    assert verified["actual"]["order_id"] == new_order_id
    assert verified["actual"]["status"] == "pending"

    user_after = backend.query("u1", "get_user_details", {"user_id": "u1"})
    assert new_order_id in user_after["orders"]
    assert user_after["payment_methods"]["gift"]["balance"] == 240.0

    # 闭环验证：新建订单推进签收后可直接走售后退货流程！
    delivered = backend.deliver_order(new_order_id)
    assert delivered["status"] == "delivered"
    after_ctx = replace(
        coord_ctx,
        capability="after_sales",
        instance_id="after-1",
        task_id="t-return",
        revision=1,
    )
    gateway.call(after_ctx, "load_skill", {"name": "return_delivered_order"})
    ret_op = gateway.call(
        after_ctx,
        "return_delivered_order_items",
        {"order_id": new_order_id, "item_ids": ["a"], "payment_method_id": "gift"},
    )
    assert ret_op["status"] == "prepared"
    ret_committed = gateway.commit(after_ctx, ret_op["operation_id"], ret_op["args"])
    assert ret_committed["result"]["status"] == "return requested"


def test_create_order_rejects_out_of_stock_and_insufficient_balance(
    shopping_gateway: tuple[ToolGateway, RetailBackend, CallContext],
) -> None:
    """缺货规格与礼品卡余额不足在准备阶段即被拒绝。"""
    gateway, backend, coord_ctx = shopping_gateway
    guide_ctx = replace(
        coord_ctx, capability="shopping_guide", instance_id="guide-2", task_id="t2", revision=1
    )
    gateway.call(guide_ctx, "load_skill", {"name": "create_order"})
    base = {
        "address1": "原地址",
        "address2": "",
        "city": "上海",
        "state": "上海",
        "country": "中国",
        "zip": "200000",
    }
    # c 在 seed_snapshot 中缺货（若无缺货项则查不可用规格）。
    snapshot = backend.export_snapshot()
    oos_item = next(
        (
            item_id
            for p in snapshot["products"].values()
            for item_id, v in p["variants"].items()
            if not v["available"]
        ),
        None,
    )
    if oos_item is not None:
        with pytest.raises(BusinessError) as oos_err:
            gateway.call(
                guide_ctx,
                "create_order",
                {**base, "item_ids": [oos_item], "payment_method_id": "card"},
            )
        assert oos_err.value.code == "variant_unavailable"

    # 购买 20 件单价 20 元商品总额 400 元 > 礼品卡余额 300 元。
    with pytest.raises(BusinessError) as bal_err:
        gateway.call(
            guide_ctx,
            "create_order",
            {**base, "item_ids": ["a"] * 20, "payment_method_id": "gift"},
        )
    assert bal_err.value.code == "insufficient_balance"


def _tool_msg(name: str, args: dict, call_id: str) -> dict:
    """构造单工具调用的假模型响应。"""
    return {
        "model": "fake",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


@pytest.mark.anyio
async def test_coordinator_shopping_guide_create_order_e2e(
    tmp_path: Path, seed_snapshot: dict, skill_catalog: SkillCatalog
) -> None:
    """端到端验证：协调者查商品、记画像、分派 shopping_guide 下单、展示卡片并确认核验。"""
    backend = RetailBackend(tmp_path / "e2e_shop.sqlite")
    backend.initialize(seed_snapshot)
    trace = Trace(tmp_path / "trace", "shop-e2e")
    gateway = ToolGateway(backend, trace, skill_catalog)
    config = AppConfig(
        root=tmp_path,
        runs_dir=tmp_path / "runs",
        llm=LLMConfig(timeout_seconds=10, max_retries=0, retry_delay_seconds=0),
        models={"flash": ModelConfig("fake", 0, 0, 0)},
    )
    state = ConversationState(SessionContext("shop-e2e"))

    child_responses = [
        _tool_msg("get_user_details", {"user_id": "u1"}, "c1"),
        _tool_msg("load_skill", {"name": "create_order"}, "c2"),
        _tool_msg(
            "create_order",
            {
                "item_ids": ["a"],
                "payment_method_id": "gift",
                "address1": "原地址",
                "address2": "",
                "city": "上海",
                "state": "上海",
                "country": "中国",
                "zip": "200000",
            },
            "c3",
        ),
        _tool_msg("finish", {"missing": [], "note": "新订单已准备，请展示确认卡片。"}, "c4"),
    ]
    child_llm = LLMClient(config, trace, FakeModel(child_responses))
    runner = SubAgentRunner(build_registry(skill_catalog), gateway, child_llm, max_steps=8)

    def coord_script():
        """按顺序生成导购检索、画像更新、下单派工与确认核验脚本。"""
        yield _tool_msg("find_user_id_by_email", {"email": "u1@example.com"}, "m1")
        yield _tool_msg("search_products", {"query": "蓝"}, "m2")
        yield _tool_msg(
            "upsert_preference",
            {
                "category": "*",
                "attribute": "颜色",
                "value": "蓝",
                "polarity": "prefer",
                "source": "explicit",
                "evidence": "用户说偏爱蓝色",
                "scope": "long_term",
            },
            "m3",
        )
        yield _tool_msg(
            "update_tasks",
            {
                "changes": [
                    {
                        "operation": "add",
                        "capability": "shopping_guide",
                        "action": "create_order",
                        "instruction": "购买规格 a，寄往默认地址，用礼品卡支付",
                    }
                ]
            },
            "m4",
        )
        yield _tool_msg("complete_plan", {"task_ids": list(state.tasks.tasks)}, "m5")
        yield _tool_msg("reply", {"message": "已为您准备好新订单，请核对下方卡片后确认。"}, "m6")
        yield _tool_msg("complete_plan", {}, "m7")
        op_ids = [op_id for task in state.tasks.tasks.values() for op_id in task.operation_ids]
        yield {
            "model": "fake",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            [
                                {"operation_id": oid, "decision": "confirm", "reason": "用户确认"}
                                for oid in op_ids
                            ],
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        yield _tool_msg("reply", {"message": "新订单已创建并核验完成！"}, "m8")

    coord_llm = LLMClient(config, trace, FakeModel(coord_script()))
    coordinator = Coordinator(gateway, runner, coord_llm, max_rounds=10)
    try:
        turn1 = await coordinator.handle_turn(
            state, "邮箱 u1@example.com，我平时偏爱蓝色，帮我买件蓝色款，用礼品卡寄默认地址。"
        )
        assert turn1["displayed"]
        assert "创建新订单" in turn1["reply"]
        assert "¥20.00" in turn1["reply"]

        turn2 = await coordinator.handle_turn(state, "确认下单")
        assert turn2["tasks"][0]["status"] == "done"
        profile = backend.query("u1", "get_user_profile", {})
        assert len(profile["preferences"]) == 1
        user = backend.query("u1", "get_user_details", {"user_id": "u1"})
        assert user["payment_methods"]["gift"]["balance"] == 280.0
        assert len(user["orders"]) == len(seed_snapshot["users"]["u1"]["orders"]) + 1
    finally:
        backend.close()
