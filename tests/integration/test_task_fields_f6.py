"""验证 F6 任务字段语义、waiting_info 状态转换与待推进纯文本反馈。"""

import asyncio
import json

from test_coordinator import (
    cancel_steps,
    cancel_task,
    task_ids,
    text_response,
    tool,
    turn,
)
from test_coordinator import runtime as runtime
from test_coordinator_boundaries import guards
from test_runtime import runtime_factory as runtime_factory

from ttwill.core.coordinator import Coordinator
from ttwill.core.task_view import task_view
from ttwill.core.tasks import TaskChange
from ttwill.llm import FakeModel


def confirm_judgment(state) -> dict:
    """为当前唯一准备项构造明确确认的独立判定响应。

    Args:
        state: 已准备并展示一个写操作的会话状态。

    Returns:
        假模型响应，将该操作判为 confirm。
    """
    operation_id = next(iter(state.tasks.tasks.values())).operation_ids[0]
    return text_response(
        json.dumps(
            [{"operation_id": operation_id, "decision": "confirm", "reason": "用户明确确认"}],
            ensure_ascii=False,
        )
    )


def test_missing_puts_task_in_waiting_info_and_blocks_dispatch(runtime, backend):
    """update_tasks 给出非空 missing 后任务进入 waiting_info，可回复、不可分派。"""

    def script(state):
        """先建缺信息任务并测试分派拒绝与 reply 放行，再补齐清空 missing 并准备。"""
        yield tool("find_user_id_by_email", {"email": "u1@example.com"})
        yield tool(
            "update_tasks",
            {
                "changes": [
                    {
                        **cancel_task("#W0000001"),
                        "missing": ["取消原因（不再需要 / 下错单）"],
                    }
                ]
            },
        )
        yield tool("dispatch_tasks", {"task_ids": task_ids(state)})
        yield tool("reply", {"message": "请问您取消订单 #W0000001 的原因是什么？"})
        yield tool(
            "update_tasks",
            {
                "changes": [
                    {
                        "operation": "update",
                        "task_id": task_ids(state)[0],
                        "capability": "order_service",
                        "action": "cancel_pending_order",
                        "order_id": "#W0000001",
                        "instruction": "取消待发货订单 #W0000001，原因：不再需要",
                        "missing": [],
                    }
                ]
            },
        )
        yield tool("dispatch_tasks", {"task_ids": task_ids(state)})
        yield tool("reply", {"message": "已准备好取消订单，请确认下方卡片。"})

    coordinator, state, gateway, fake, child = runtime(script, cancel_steps("#W0000001"))
    before = backend.export_snapshot()

    first = turn(coordinator, state, "帮我取消 #W0000001")
    assert first["tasks"][0]["status"] == "waiting_info"
    assert first["tasks"][0]["missing"] == ["取消原因（不再需要 / 下错单）"]
    assert first["displayed"] == []
    assert first["reply"] == "请问您取消订单 #W0000001 的原因是什么？"
    dispatch_error = json.loads(fake.requests[3]["messages"][-2]["content"])
    assert dispatch_error["error"] == "invalid_tool_call"
    assert "缺信息任务" in dispatch_error["reason"]
    assert child.requests == []
    assert backend.export_snapshot() == before

    second = turn(coordinator, state, "不再需要了")
    assert second["tasks"][0]["status"] == "pending_confirm"
    assert second["tasks"][0]["missing"] == []
    assert len(second["displayed"]) == 1
    assert len(child.requests) == 3
    assert backend.export_snapshot() == before


def test_missing_allows_plain_text_reply_and_restores_conditional_when_cleared(runtime):
    """缺信息任务允许纯文本回复；带有业务条件时清空 missing 回到 conditional。"""

    def script(state):
        """先建带条件与缺信息的任务并纯文本追问，再清空 missing 验证回到 conditional。"""
        yield tool("find_user_id_by_email", {"email": "u1@example.com"})
        yield tool(
            "update_tasks",
            {
                "changes": [
                    {
                        **cancel_task("#W0000001"),
                        "condition": "若换货缺货无法办理则改为取消",
                        "missing": ["取消原因"],
                    }
                ]
            },
        )
        yield text_response("如果改为取消，请先告知取消原因。")
        yield tool(
            "update_tasks",
            {
                "changes": [
                    {
                        "operation": "update",
                        "task_id": task_ids(state)[0],
                        "capability": "order_service",
                        "action": "cancel_pending_order",
                        "order_id": "#W0000001",
                        "instruction": "取消待发货订单 #W0000001，原因：不再需要",
                        "condition": "若换货缺货无法办理则改为取消",
                        "missing": [],
                    }
                ]
            },
        )
        yield tool("dispatch_tasks", {"task_ids": task_ids(state)})
        yield tool("reply", {"message": "已准备好取消操作，请确认。"})

    coordinator, state, gateway, _, _ = runtime(script, cancel_steps("#W0000001"))
    first = turn(coordinator, state, "不行就取消 #W0000001")
    assert first["tasks"][0]["status"] == "waiting_info"
    assert first["reply"] == "如果改为取消，请先告知取消原因。"
    assert guards(gateway) == []

    second = turn(coordinator, state, "原因是不再需要，现在办吧")
    assert second["tasks"][0]["status"] == "pending_confirm"
    assert second["tasks"][0]["condition"] == "若换货缺货无法办理则改为取消"
    assert second["tasks"][0]["missing"] == []


def test_subagent_need_info_path_unchanged(runtime):
    """子 Agent 返回缺信息进入 waiting_info 的原有路径保持不变。"""

    def script(state):
        """建无 missing 的 pending 任务，分派给返回 need_info 的子 Agent 后回复追问。"""
        yield tool("find_user_id_by_email", {"email": "u1@example.com"})
        yield tool("update_tasks", {"changes": [cancel_task("#W0000001")]})
        yield tool("dispatch_tasks", {"task_ids": task_ids(state)})
        yield tool("reply", {"message": "请补充取消原因后再为您准备。"})

    child_steps = [
        tool("get_order_details", {"order_id": "#W0000001"}),
        tool("finish", {"missing": ["取消原因"], "note": "缺少取消原因，无法准备取消"}),
    ]
    coordinator, state, _, _, _ = runtime(script, child_steps)
    result = turn(coordinator, state, "取消 #W0000001")
    assert result["tasks"][0]["status"] == "waiting_info"
    assert result["tasks"][0]["missing"] == ["取消原因"]
    assert result["displayed"] == []


def test_replay_task98_turn8_missing_allows_asking_cancel_reason(runtime, backend):
    """回放 98 第 8 轮场景：旧操作提交后新建缺原因取消任务，纯文本追问顺利送达。"""
    followup_question = (
        "您的第一笔取消已提交成功。关于订单 #W0000002，取消是整单取消，"
        "请问您的取消原因是「不再需要」还是「下错单」？"
    )

    def script(state):
        """第一轮准备 #W0000001；第二轮确认并新增缺取消原因的 #W0000002，直接纯文本追问。"""
        yield tool("find_user_id_by_email", {"email": "u1@example.com"})
        yield tool("update_tasks", {"changes": [cancel_task("#W0000001")]})
        yield tool("dispatch_tasks", {"task_ids": task_ids(state)})
        yield tool("reply", {"message": "已准备好取消 #W0000001，请确认。"})
        yield tool(
            "update_tasks",
            {
                "changes": [
                    {
                        "operation": "add",
                        "capability": "order_service",
                        "action": "cancel_pending_order",
                        "order_id": "#W0000002",
                        "instruction": "取消待发货订单 #W0000002",
                        "missing": ["取消原因（不再需要 / 下错单）", "是否接受整单取消"],
                    }
                ]
            },
        )
        yield tool("complete_plan", {})
        yield text_response(followup_question)
        yield text_response('{"claims": []}')

    coordinator, state, gateway, _, _ = runtime(script, cancel_steps("#W0000001"))
    turn(coordinator, state, "取消 #W0000001")
    coordinator.judge.llm.backend = FakeModel([confirm_judgment(state)])

    second = turn(coordinator, state, "确认。另外帮我把 #W0000002 也取消掉。")
    by_order = {task["order_id"]: task for task in second["tasks"]}
    assert by_order["#W0000001"]["status"] == "done"
    assert by_order["#W0000002"]["status"] == "waiting_info"
    assert by_order["#W0000002"]["condition"] is None
    assert by_order["#W0000002"]["missing"] == ["取消原因（不再需要 / 下错单）", "是否接受整单取消"]
    assert second["reply"] == followup_question
    assert guards(gateway) == []
    orders = backend.export_snapshot()["orders"]
    assert orders["#W0000001"]["status"] == "cancelled"
    assert orders["#W0000002"]["status"] == "delivered"


def test_plain_text_with_actionable_task_records_pending_tasks_guard_and_reuses_notice(runtime):
    """存在可推进任务时直接输出纯文本，记录 coordinator_pending_tasks 并复用与 reply 一致的提示。"""

    def script(state):
        """建立 pending 任务后先尝试纯文本、再尝试 reply，最后按提示分派并回复。"""
        yield tool("find_user_id_by_email", {"email": "u1@example.com"})
        yield tool("update_tasks", {"changes": [cancel_task("#W0000001")]})
        yield text_response("接下来为您提交取消。")
        yield tool("reply", {"message": "直接调用 reply 也会收到同一提示。"})
        yield tool("dispatch_tasks", {"task_ids": task_ids(state)})
        yield tool("reply", {"message": "已准备好取消订单，请核对卡片。"})

    coordinator, state, gateway, fake, _ = runtime(script, cancel_steps("#W0000001"))
    result = turn(coordinator, state, "取消 #W0000001")
    tid = result["tasks"][0]["id"]
    expected_notice = (
        f"任务仍需推进或判断条件：{[tid]}；先分派、补充缺失信息或撤销不再需要的条件分支"
    )
    # 纯文本拒绝的反馈与 reply 工具拒绝的 reason 完全一致（尾部 -1 为权威任务状态快照）
    plain_feedback = fake.requests[3]["messages"][-2]["content"]
    reply_tool_outcome = json.loads(fake.requests[4]["messages"][-2]["content"])
    assert plain_feedback == expected_notice
    assert reply_tool_outcome["error"] == "invalid_tool_call"
    assert reply_tool_outcome["reason"] == plain_feedback
    assert "多个只读业务工具" not in plain_feedback
    assert [event["name"] for event in guards(gateway)] == [
        "coordinator_pending_tasks",
        "coordinator_tool",
    ]
    assert result["tasks"][0]["status"] == "pending_confirm"
    assert len(result["displayed"]) == 1


def test_prompt_and_task_change_schema_explain_field_roles(runtime):
    """协调者系统提示与 TaskChange schema 均明确 instruction、condition、missing 的职责边界。"""
    coordinator, state, _, _, _ = runtime(lambda _: iter([]), [])
    system_prompt = coordinator._messages(state)[0]["content"]
    assert "condition 仅写任务之间的业务依赖" in system_prompt
    assert "不要把用户确认" in system_prompt
    assert "missing 非空时任务自动进入 waiting_info" in system_prompt

    schema = TaskChange.model_json_schema()
    props = schema["properties"]
    assert "办理要求" in props["instruction"]["description"]
    assert "业务依赖" in props["condition"]["description"]
    assert "用户确认" in props["condition"]["description"]
    assert "waiting_info" in props["missing"]["description"]


def test_waiting_info_persists_through_checkpoint_recovery_and_task_view(runtime_factory):
    """update_tasks(missing=...) 产生的 waiting_info 在检查点恢复、对账与视图投影中保持不变。"""

    async def scenario():
        """第一段聊天创建 waiting_info 任务并暂停；关闭后重开新会话验身份恢复，核对状态与视图。"""

        def first_script(_ids):
            """在持久会话中创建缺信息取消任务并回复追问。"""
            yield tool(
                "update_tasks",
                {
                    "changes": [
                        {
                            **cancel_task("#W0000001"),
                            "missing": ["取消原因（不再需要 / 下错单）"],
                        }
                    ]
                },
            )
            yield tool("reply", {"message": "请告知取消原因。"})

        async with runtime_factory("session-1", first_script, []) as (first_runtime, *_):
            await first_runtime.open_session("find_user_id_by_email", {"email": "u1@example.com"})
            first = await first_runtime.send_message("帮我取消 #W0000001")
            assert first["tasks"][0]["status"] == "waiting_info"
            assert first["tasks"][0]["missing"] == ["取消原因（不再需要 / 下错单）"]
            projected = task_view(first["tasks"][0])
            assert projected["status"] == "waiting_info"
            assert projected["missing"] == ["取消原因（不再需要 / 下错单）"]

        async with runtime_factory("session-2", lambda _ids: iter([]), []) as (
            resumed_runtime,
            *_,
        ):
            opened = await resumed_runtime.open_session(
                "find_user_id_by_email", {"email": "u1@example.com"}
            )
            assert opened["resumed"] is True
            assert opened["tasks"][0]["status"] == "waiting_info"
            assert opened["tasks"][0]["missing"] == ["取消原因（不再需要 / 下错单）"]
            assert resumed_runtime.coordinator._actionable(resumed_runtime.state) == []

    asyncio.run(scenario())
    assert isinstance(Coordinator, type)
