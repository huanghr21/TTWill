"""回放 28 第三单未建任务时的虚构完成正文，验证 F8 拦截后重写放行且不写入业务库。"""

import json

import pytest
from test_coordinator import runtime as runtime
from test_coordinator import text_response, tool, turn


@pytest.mark.parametrize("plain_text", [False, True])
def test_28_uncreated_return_is_blocked_by_claim_guard_and_rewritten(runtime, plain_text):
    """28 第三单虚构完成被 F8 完成声明护栏拦截，不发送原虚构文案，重写后安全送达。"""
    fabricated = (
        "您的退货申请已提交成功：\n\n- 订单号：#W5565470\n"
        "- 退货商品：机械键盘、宠物床\n- 订单状态：退货申请中\n\n"
        "同订单的电热水壶不受影响。"
    )
    rewritten = "我先核对您订单 #W5565470 的退货明细，确认退货商品与退款方式后再为您准备。"

    def script(state):
        """验证身份后重放第三单虚构完成正文，抽取命中拦截后改写为合规回复。"""
        yield tool("find_user_id_by_email", {"email": "u1@example.com"})
        yield text_response(fabricated) if plain_text else tool("reply", {"message": fabricated})
        yield text_response(
            json.dumps(
                {"claims": [{"order_id": "#W5565470", "action": "return_delivered_order_items"}]}
            )
        )
        yield text_response(rewritten) if plain_text else tool("reply", {"message": rewritten})

    coordinator, state, gateway, _, child = runtime(script, [])
    before = gateway.backend.export_snapshot()
    result = turn(coordinator, state, "确认")
    assert result["reply"] == rewritten
    assert result["tasks"] == [] and result["displayed"] == []
    assert gateway.backend.export_snapshot() == before and child.requests == []
    events = [json.loads(line) for line in gateway.trace.path.read_text().splitlines()]
    guard_events = [
        event["attrs"]
        for event in events
        if event["event"] == "end"
        and event["kind"] == "guard"
        and event["name"] == "reply_claim_guard"
        and event["attrs"].get("allowed") is False
    ]
    assert len(guard_events) == 1
    assert "#W5565470:return_delivered_order_items" in guard_events[0]["reason"]
