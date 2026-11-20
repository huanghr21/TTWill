"""回放第三单未建任务时的真实正文，验证观察记录不会变成回复拦截。"""

import json

import pytest
from test_coordinator import runtime as runtime
from test_coordinator import text_response, tool, turn


@pytest.mark.parametrize("plain_text", [False, True])
def test_28_uncreated_return_is_observed_without_rewriting_reply(runtime, plain_text):
    """28 第三单虚构完成原样送达并标记订单动作候选，不编造任务或业务写入。"""
    message = (
        "您的退货申请已提交成功：\n\n- 订单号：#W5565470\n"
        "- 退货商品：机械键盘、宠物床\n- 订单状态：退货申请中\n\n"
        "同订单的电热水壶不受影响。"
    )

    def script(state):
        """验证身份后重放第三单正文，不调用建任务、准备或提交工具。"""
        yield tool("find_user_id_by_email", {"email": "u1@example.com"})
        yield text_response(message) if plain_text else tool("reply", {"message": message})

    coordinator, state, gateway, _, child = runtime(script, [])
    before = gateway.backend.export_snapshot()
    result = turn(coordinator, state, "确认")
    assert result["reply"] == message
    assert result["tasks"] == [] and result["displayed"] == []
    assert gateway.backend.export_snapshot() == before and child.requests == []
    events = [json.loads(line) for line in gateway.trace.path.read_text().splitlines()]
    claim = next(
        event["attrs"]
        for event in events
        if event["event"] == "end" and event["kind"] == "reply_claim"
    )
    assert claim["message"] == message and claim["tasks"] == []
    assert [(item["order_id"], item["action"]) for item in claim["unsupported_orders"]] == [
        ("#W5565470", "return_delivered_order_items")
    ]
