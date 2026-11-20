"""验证待确认阶段反馈能引导下一次决策恢复，授权与轮数边界保持不变。"""

import asyncio
import json

import pytest
from test_coordinator import cancel_steps, cancel_task, task_ids, text_response, tool, turn
from test_coordinator import runtime as runtime
from test_coordinator_boundaries import guards

from ttwill.core.coordinator import PREPARED_STOP_NOTICE
from ttwill.llm import FakeModel


def unrelated_judgment(state) -> dict:
    """为当前唯一准备项构造追问不构成授权的独立判定。

    Args:
        state: 已准备并展示一个写操作的会话状态。

    Returns:
        假模型响应，将该操作判为 unrelated，保留准备状态和订单占用。
    """
    operation_id = next(iter(state.tasks.tasks.values())).operation_ids[0]
    return text_response(
        json.dumps(
            [{"operation_id": operation_id, "decision": "unrelated", "reason": "用户仅追问费用"}],
            ensure_ascii=False,
        )
    )


def test_plain_text_stage_feedback_recovers_on_next_decision(runtime, backend):
    """正确解释先被阶段拒绝，下一决策结束计划后原文送达，卡片及未授权状态保留。"""
    explanation = "原订单金额是历史已付款；这次取消只按确认卡片中的原支付方式退款。"

    def script(state):
        """先展示真实操作，再重放解释、结束计划与显式回复三次协调决策。"""
        yield tool("find_user_id_by_email", {"email": "u1@example.com"})
        yield tool("update_tasks", {"changes": [cancel_task("#W0000001")]})
        yield tool("dispatch_tasks", {"task_ids": task_ids(state)})
        yield tool("reply", {"message": "请核对取消订单的信息。"})
        yield text_response(explanation)
        yield tool("complete_plan", {})
        yield tool("reply", {"message": explanation})

    coordinator, state, gateway, fake, child = runtime(script, cancel_steps("#W0000001"))
    first = turn(coordinator, state, "取消 #W0000001")
    judge = FakeModel([unrelated_judgment(state)])
    coordinator.judge.llm.backend = judge
    before = backend.export_snapshot()

    async def scenario():
        """逐次推进实际决策，核对拒绝时未判定、下一次才使用真实追问判定。"""
        work = coordinator.begin_turn(state, "这次会退到哪里，原订单金额是怎么回事？")
        await coordinator.advance_turn(state, work)
        assert work.rounds == 1 and work.result is None and work.confirmed is False
        assert len(work.invalid_outputs) == 1
        assert work.invalid_outputs[0]["content"] == explanation
        assert judge.requests == []
        assert not any(item["role"] == "assistant" for item in work.messages[work.base_messages :])
        feedback = work.messages[-1]
        assert feedback["role"] == "user"
        assert "先判定本条用户原话" in feedback["content"]
        assert "有改口或撤销先调用 update_tasks" in feedback["content"]
        assert "complete_plan({})" in feedback["content"]
        assert "文本没有发送给用户" in feedback["content"]
        assert "多个只读业务工具" not in feedback["content"]
        assert state.history[-1]["role"] == "user"
        assert backend.export_snapshot() == before

        await coordinator.advance_turn(state, work)
        assert work.rounds == 2 and work.confirmed is True and work.result is None
        assert len(judge.requests) == 1
        judged = json.loads(judge.requests[0]["messages"][-1]["content"])
        assert judged["user_message"] == work.user_message
        assert judged["assistant_reply"] == first["reply"]
        assert judged["displayed"] == [
            {key: shown[key] for key in ("operation_id", "content")} for shown in first["displayed"]
        ]
        assert fake.requests[-1]["messages"][-1] == feedback
        assert work.decisions[0]["decision"] == "unrelated"

        await coordinator.advance_turn(state, work)
        result = work.result
        assert result["rounds"] == 3
        assert result["reply"].startswith(explanation + "\n\n")
        assert len(result["displayed"]) == 1
        shown = result["displayed"][0]
        assert shown["operation_id"] == first["displayed"][0]["operation_id"]
        assert shown["args"] == first["displayed"][0]["args"]
        assert shown["preview"] == first["displayed"][0]["preview"]
        assert shown["content"] in result["reply"]
        assert result["tasks"][0]["status"] == "pending_confirm"
        assert state.history[-1]["content"] == result["reply"]

    asyncio.run(scenario())
    assert len(child.requests) == 3 and len(judge.requests) == 1
    assert not any(record["kind"] == "commit" for record in gateway.records)
    assert backend.export_snapshot() == before
    assert [event["name"] for event in guards(gateway)] == ["coordinator_stage"]


@pytest.mark.parametrize("name", ["reply", "dispatch_tasks", "transfer_to_human_agents"])
def test_tool_stage_rejection_explains_current_message_judgment(runtime, backend, name):
    """三种越过待确认阶段的工具都收到同样的处理原话指引，拒绝本身不触发提交。"""

    def script(state):
        """在旧卡片有效时伪造阶段外调用，随后合法判定追问并继续展示原操作。"""
        yield tool("find_user_id_by_email", {"email": "u1@example.com"})
        yield tool("update_tasks", {"changes": [cancel_task("#W0000001")]})
        yield tool("dispatch_tasks", {"task_ids": task_ids(state)})
        yield tool("reply", {"message": "请核对取消订单的信息。"})
        arguments = {
            "reply": {"message": "直接回复费用说明。"},
            "dispatch_tasks": {"task_ids": task_ids(state)},
            "transfer_to_human_agents": {"summary": "用户追问费用", "message": "直接转人工。"},
        }
        yield tool(name, arguments[name])
        assert not any(record["kind"] == "commit" for record in gateway.records)
        yield tool("complete_plan", {})
        yield tool("reply", {"message": "费用按当前确认卡片展示，您还没有授权提交。"})

    coordinator, state, gateway, fake, child = runtime(script, cancel_steps("#W0000001"))
    first = turn(coordinator, state, "取消 #W0000001")
    coordinator.judge.llm.backend = FakeModel([unrelated_judgment(state)])
    before = backend.export_snapshot()
    result = turn(coordinator, state, "先解释费用")
    outcome = json.loads(fake.requests[-2]["messages"][-1]["content"])
    assert outcome["error"] == "invalid_tool_call"
    assert "先判定本条用户原话" in outcome["reason"]
    assert "有改口或撤销先调用 update_tasks" in outcome["reason"]
    assert "complete_plan({})" in outcome["reason"]
    assert result["rounds"] == 3
    assert result["displayed"][0]["operation_id"] == first["displayed"][0]["operation_id"]
    assert result["tasks"][0]["status"] == "pending_confirm"
    assert state.handoff is None and len(child.requests) == 3
    assert backend.export_snapshot() == before
    assert [event["name"] for event in guards(gateway)] == ["coordinator_tool"]


def test_plain_text_stage_rejection_still_counts_toward_round_limit(runtime, backend):
    """阶段提示不免除协调决策计数，达到上限仍停下并保留可重新确认的操作。"""

    def script(state):
        """准备展示后只给出阶段外文本，验证不自动调用确认判定。"""
        yield tool("find_user_id_by_email", {"email": "u1@example.com"})
        yield tool("update_tasks", {"changes": [cancel_task("#W0000001")]})
        yield tool("dispatch_tasks", {"task_ids": task_ids(state)})
        yield tool("reply", {"message": "请核对取消订单的信息。"})
        yield text_response("这里是尚未判定追问的解释。")

    coordinator, state, gateway, _, _ = runtime(script, cancel_steps("#W0000001"))
    first = turn(coordinator, state, "取消 #W0000001")
    before = backend.export_snapshot()
    coordinator.max_rounds = 1
    result = turn(coordinator, state, "先解释费用")
    assert result["rounds"] == 1 and result["confirmation_results"] == []
    assert result["tasks"][0]["status"] == "pending_confirm"
    assert result["reply"].startswith(PREPARED_STOP_NOTICE)
    assert result["displayed"][0]["operation_id"] == first["displayed"][0]["operation_id"]
    assert coordinator.judge.llm.backend.requests == []
    assert not any(record["kind"] == "commit" for record in gateway.records)
    assert backend.export_snapshot() == before
    assert [event["name"] for event in guards(gateway)] == [
        "coordinator_stage",
        "coordinator_limit",
    ]
