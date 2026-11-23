"""F8 同单顺序互斥、无卡征求同意、虚构完成核对与角色标签检测离线回归测试。"""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from ttwill.backend import BusinessError, RetailBackend
from ttwill.core.confirmation import _PROMPT, ConfirmationJudge
from ttwill.core.coordinator import ConversationState, Coordinator
from ttwill.core.reply_guards import (
    ROLE_TAG_WARNING,
    CompletionClaimGuard,
    check_consent_without_card,
    detect_role_tags,
    needs_claim_extraction,
)
from ttwill.core.tasks import Task, TaskChange, TaskStore
from ttwill.gateway import CallContext, SessionContext, ToolGateway
from ttwill.gateway.skills import SkillCatalog
from ttwill.llm.types import LLMError, ModelResponse, Usage
from ttwill.tracing import Trace


def _seed_snapshot() -> dict:
    """构造含待发货与已送达订单的最小业务快照。"""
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
                "orders": ["#W1845024", "#W7181492"],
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
                        "name": "办公椅",
                        "product_id": "1001",
                        "item_id": "2001",
                        "price": 100.0,
                        "options": {},
                    }
                ],
                "fulfillments": [],
                "status": "pending",
                "payment_history": [],
            },
            "#W7181492": {
                "order_id": "#W7181492",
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
                        "name": "办公椅",
                        "product_id": "1001",
                        "item_id": "2001",
                        "price": 100.0,
                        "options": {},
                    }
                ],
                "fulfillments": [{"tracking_id": ["T001"], "item_ids": ["2001"]}],
                "status": "delivered",
                "payment_history": [],
            },
        },
        "products": {
            "1001": {
                "name": "办公椅",
                "product_id": "1001",
                "variants": {
                    "2001": {"item_id": "2001", "options": {}, "available": True, "price": 100.0},
                    "2002": {"item_id": "2002", "options": {}, "available": True, "price": 120.0},
                },
            }
        },
    }


def _make_gateway(tmp_path: Path, skill_catalog: SkillCatalog) -> ToolGateway:
    """初始化测试业务库与工具网关。"""
    backend = RetailBackend(tmp_path / "business.sqlite")
    backend.initialize(_seed_snapshot())
    trace = Trace(tmp_path / "trace.jsonl", "session-f8")
    return ToolGateway(backend, trace, skill_catalog)


def _verified_context(gateway: ToolGateway) -> CallContext:
    """完成身份验证并返回协调者上下文。"""
    session = SessionContext("session-f8")
    context = CallContext(session, "coordinator", "coord-1")
    gateway.call(
        context,
        "find_user_id_by_name_zip",
        {"first_name": "静", "last_name": "吴", "zip": "100020"},
    )
    return context


def _fake_llm(trace: Trace, contents: list[str | Exception]) -> MagicMock:
    """构造按顺序返回预设文本或抛出异常的假模型调用层。"""
    llm = MagicMock()
    llm.trace = trace
    llm.config.models = {"flash": MagicMock()}
    queue = list(contents)

    async def _complete(*_args, **_kwargs) -> ModelResponse:
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return ModelResponse(
            message={"role": "assistant", "content": item},
            usage=Usage(input_tokens=0, output_tokens=0),
            model="fake-flash",
            finish_reason="stop",
            raw={},
        )

    llm.complete = AsyncMock(side_effect=_complete)
    return llm


def test_delivered_return_and_exchange_are_mutually_exclusive(
    tmp_path: Path, skill_catalog: SkillCatalog
) -> None:
    """同一已送达订单不能同时存在有效的退货与换货任务；撤销旧任务后可切换。"""
    gateway = _make_gateway(tmp_path, skill_catalog)
    context = _verified_context(gateway)
    store = TaskStore()

    added = store.apply(
        [
            TaskChange(
                operation="add",
                capability="after_sales",
                action="return_delivered_order_items",
                order_id="#W7181492",
                instruction="退货 2001",
            )
        ],
        gateway,
        context,
    )
    return_id = added[0]["task_id"]

    with pytest.raises(BusinessError) as exc_info:
        store.apply(
            [
                TaskChange(
                    operation="add",
                    capability="after_sales",
                    action="exchange_delivered_order_items",
                    order_id="#W7181492",
                    instruction="换货 2001 -> 2002",
                )
            ],
            gateway,
            context,
        )
    assert exc_info.value.code == "invalid_task_change"
    assert "同一已送达订单只能退货或换货其一" in str(exc_info.value)

    switched = store.apply(
        [
            TaskChange(operation="cancel", task_id=return_id, reason="用户改选换货"),
            TaskChange(
                operation="add",
                capability="after_sales",
                action="exchange_delivered_order_items",
                order_id="#W7181492",
                instruction="换货 2001 -> 2002",
            ),
        ],
        gateway,
        context,
    )
    assert len(switched) == 2
    assert store.tasks[switched[1]["task_id"]].action == "exchange_delivered_order_items"


@pytest.mark.anyio
async def test_pending_items_blocked_until_address_or_payment_done(
    tmp_path: Path, skill_catalog: SkillCatalog
) -> None:
    """待发货订单存在未结束的改地址/改支付任务时，分派改商品会被护栏拦下。"""
    gateway = _make_gateway(tmp_path, skill_catalog)
    context = _verified_context(gateway)
    runner = MagicMock()
    runner.registry.catalog.return_value = []
    runner.run = AsyncMock(
        return_value={
            "status": "need_info",
            "missing": ["新地址"],
            "actions": [],
            "facts": [],
            "operation_ids": [],
            "note": "",
            "reason": None,
        }
    )
    llm = _fake_llm(gateway.trace, [])
    coordinator = Coordinator(gateway, runner, llm, max_rounds=4, judge=MagicMock())
    state = ConversationState(context.session)

    res = state.tasks.apply(
        [
            TaskChange(
                operation="add",
                capability="order_service",
                action="modify_pending_order_address",
                order_id="#W1845024",
                instruction="修改地址",
            ),
            TaskChange(
                operation="add",
                capability="order_service",
                action="modify_pending_order_items",
                order_id="#W1845024",
                instruction="修改商品",
            ),
        ],
        gateway,
        context,
    )
    addr_id = res[0]["task_id"]
    items_id = res[1]["task_id"]

    # 即使先传 items_id 再传 addr_id，商品修改仍被拦截，地址修改正常分派。
    outcome = await coordinator._dispatch(state, context, [items_id, addr_id])
    assert [item["task_id"] for item in outcome["dispatched"]] == [addr_id]
    assert len(outcome["blocked"]) == 1
    assert outcome["blocked"][0]["task_id"] == items_id
    assert "先完成地址或支付方式修改" in outcome["blocked"][0]["reason"]

    # 地址任务完成后，商品修改恢复可分派。
    state.tasks.tasks[addr_id].status = "done"
    outcome2 = await coordinator._dispatch(state, context, [items_id])
    assert [item["task_id"] for item in outcome2["dispatched"]] == [items_id]
    assert outcome2["blocked"] == []


@pytest.mark.parametrize(
    ("message", "expected_rule"),
    [
        ("确认无误后我将为您提交退货申请。", "确认后为您办"),
        ("请您确认一下，我就为您取消该订单。", "请确认…为您办"),
        ("如果没有问题，请回复“确认”即可。", "回复确认"),
        ("请点击下方卡片确认提交。", "点击/按钮/下方卡片"),
        ("请问您是否确认要修改该订单地址？", "是否确认办"),
        ("请确认：申请退货（订单 #W7181492）\n· 退货商品：办公椅", "正文仿卡片"),
    ],
)
def test_consent_without_card_blocks_all_six_patterns(message: str, expected_rule: str) -> None:
    """无真实卡片时 6 类征求同意或仿卡片措辞均被拦截；有卡片或纯信息核对不误拦。"""
    assert check_consent_without_card(message, []) == expected_rule
    assert check_consent_without_card(message, [{"operation_id": "op-1"}]) is None


def test_consent_without_card_allows_info_clarification() -> None:
    """仅核对规格或退款去向的提问不被误判为征求办理同意。"""
    assert check_consent_without_card("请确认您想换成什么颜色和尺码，差价退到哪里？", []) is None
    assert check_consent_without_card("请问这两件商品都要退吗？可以吗？", []) is None


@pytest.mark.anyio
async def test_completion_claim_guard_blocks_unverified_and_fail_closes(
    tmp_path: Path, skill_catalog: SkillCatalog
) -> None:
    """虚构完成被抽取核对拦下；否定句/已核验完成放行；抽取失败时 fail-closed 拦下。"""
    gateway = _make_gateway(tmp_path, skill_catalog)

    done_task = Task(
        id="t-done",
        capability="after_sales",
        action="return_delivered_order_items",
        instruction="退货",
        order_id="#W7181492",
        status="done",
        facts=[{"verification": {"operation_id": "op-1", "verified": True}}],
    )
    pending_task = Task(
        id="t-pending",
        capability="order_service",
        action="cancel_pending_order",
        instruction="取消",
        order_id="#W1845024",
        status="pending_confirm",
    )

    # 已核验完成的订单跳过抽取。
    assert not needs_claim_extraction("订单 #W7181492 的退货申请已提交成功。", [done_task])
    # 无订单号且对话 0 次完成 -> 需触发抽取（覆盖 28 号题场景）。
    assert needs_claim_extraction("您的退货申请已为您提交。", [pending_task])

    # 1. 抽取出未核验完成的声明 -> 拦截。
    llm1 = _fake_llm(
        gateway.trace,
        [json.dumps({"claims": [{"order_id": "#W1845024", "action": "cancel_pending_order"}]})],
    )
    guard1 = CompletionClaimGuard(llm1, model_tier="flash")
    blocked = await guard1.check("订单 #W1845024 已为您取消成功。", [pending_task])
    assert blocked is not None
    assert blocked["blocked"] is True
    assert "#W1845024:cancel_pending_order" in blocked["reason"]

    # 2. 抽取返回空列表（否定句/状态说明）-> 放行。
    llm2 = _fake_llm(gateway.trace, [json.dumps({"claims": []})])
    guard2 = CompletionClaimGuard(llm2, model_tier="flash")
    assert await guard2.check("订单 #W1845024 已确认不取消，整单保留。", [pending_task]) is None

    # 3. 抽取调用失败或返回非法 JSON -> fail-closed 拦下。
    llm3 = _fake_llm(gateway.trace, [LLMError("timeout"), "not-json"])
    guard3 = CompletionClaimGuard(llm3, model_tier="flash")
    fail1 = await guard3.check("订单 #W1845024 已提交取消。", [pending_task])
    fail2 = await guard3.check("订单 #W1845024 已提交取消。", [pending_task])
    assert fail1 is not None and fail1["blocked"] is True
    assert fail2 is not None and fail2["blocked"] is True


@pytest.mark.anyio
async def test_role_tag_detection_state_warning_and_judge_trace(
    tmp_path: Path, skill_catalog: SkillCatalog
) -> None:
    """检测行首角色标签及拼接台词，写入权威状态提醒与确认判定轨迹，且不删原文。"""
    assert detect_role_tags("全部确认。\nuser好的，已为您提交成功。")
    assert detect_role_tags("assist还有运动鞋要退。")
    assert detect_role_tags("客服：已为您办好")
    assert detect_role_tags("我的 username 是 jing_wu，请帮我查下客服人员电话。") == []

    gateway = _make_gateway(tmp_path, skill_catalog)
    context = _verified_context(gateway)
    state = ConversationState(context.session)
    raw_msg = "我确认了。\nuser好的，已为您提交退货申请。"

    snap = Coordinator.state_snapshot(state, raw_msg)
    assert snap["input_warning"] == ROLE_TAG_WARNING
    assert "input_warning" not in Coordinator.state_snapshot(state, "普通用户消息")

    # ConfirmationJudge 提示含多轮拼接说明，轨迹记录 role_tag_detected=True。
    assert "多轮台词拼在一条消息里" in _PROMPT
    llm = _fake_llm(
        gateway.trace,
        [json.dumps([{"operation_id": "op-1", "decision": "confirm", "reason": "用户说我确认了"}])],
    )
    judge = ConfirmationJudge(llm, model_tier="flash")
    decisions = await judge.judge(
        raw_msg,
        [{"operation_id": "op-1", "content": "请确认：申请退货（订单 #W7181492）"}],
        assistant_reply="请核对以下退货申请。",
    )
    assert decisions[0]["decision"] == "confirm"
    events = [json.loads(line) for line in gateway.trace.path.read_text().splitlines()]
    judge_spans = [
        ev
        for ev in events
        if ev["event"] == "end" and ev["kind"] == "confirmation" and ev["name"] == "judge"
    ]
    assert judge_spans[-1]["attrs"]["role_tag_detected"] is True
    assert judge_spans[-1]["attrs"]["user_message"] == raw_msg


@pytest.mark.anyio
async def test_coordinator_blocks_consent_and_fake_claim_then_rewrites(
    tmp_path: Path, skill_catalog: SkillCatalog
) -> None:
    """端到端：无卡征求同意和虚构完成依次被拦截，重写后正常送达。"""
    gateway = _make_gateway(tmp_path, skill_catalog)
    context = _verified_context(gateway)
    runner = MagicMock()
    runner.registry.catalog.return_value = []
    # 第 1 次回复命中 #2/#4，第 2 次回复命中 #3 预筛（紧接着第 3 次是抽取调用），第 4 次重写通过。
    llm = _fake_llm(
        gateway.trace,
        [
            "请点击下方卡片确认提交退货申请。",
            "订单 #W7181492 的退货申请已为您提交成功。",
            json.dumps(
                {"claims": [{"order_id": "#W7181492", "action": "return_delivered_order_items"}]}
            ),
            "请问您确认要退哪件商品？我先帮您核对退款方式。",
        ],
    )
    coordinator = Coordinator(gateway, runner, llm, max_rounds=4, judge=MagicMock())
    state = ConversationState(context.session)

    result = await coordinator.handle_turn(state, "我想退货")
    assert result["reply"] == "请问您确认要退哪件商品？我先帮您核对退款方式。"
    assert result["rounds"] == 3
    events = [json.loads(line) for line in gateway.trace.path.read_text().splitlines()]
    guard_names = [
        ev["name"]
        for ev in events
        if ev["event"] == "end" and ev["kind"] == "guard" and ev["attrs"].get("allowed") is False
    ]
    assert "reply_consent_without_card" in guard_names
    assert "reply_claim_guard" in guard_names
