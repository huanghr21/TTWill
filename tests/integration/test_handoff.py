"""以假模型及真实 SQLite 验证转人工授权边界、线程终态和检查点恢复。"""

import asyncio
import json
from copy import deepcopy

import pytest
from pydantic import ValidationError
from test_runtime import child_script, open_u1, prepare_script, tool
from test_runtime import runtime_factory as runtime_factory

from ttwill.backend import request_key
from ttwill.core.coordinator import (
    HANDOFF_NOTICE,
    HANDOFF_SUFFIX,
    TransferToHumanAgents,
)
from ttwill.core.recovery import reconcile_restored_tasks
from ttwill.core.runtime import _snapshot
from ttwill.core.task_view import task_view
from ttwill.core.tasks import Task, TaskChange
from ttwill.gateway import BusinessError, CallContext

TRANSFER = {"summary": "用户要求人工继续处理剩余事项", "message": "正在为您转接人工客服。"}


@pytest.mark.parametrize(
    "fields",
    [{"summary": " "}, {"message": "\n"}, {"summary": 1}, {"message": None}, {"extra": True}],
)
def test_handoff_parameters_reject_blank_or_unowned_fields(fields):
    """转接摘要和用户正文须为非空文字，不接受未声明字段。"""
    with pytest.raises(ValidationError):
        TransferToHumanAgents.model_validate(TRANSFER | fields)


@pytest.mark.parametrize("natural_reopen", [False, True])
def test_empty_task_handoff_persists_and_never_calls_model_after_restore(
    runtime_factory, natural_reopen
):
    """空任务表的已认证线程仍持久保存转接，重新验证后固定回复且不再决策。"""

    def script(ids):
        """在用户明确要求后转接，没有业务任务也保存线程终态。"""
        yield tool("transfer_to_human_agents", TRANSFER)

    def reopen_script(ids):
        """自然身份接入只允许一次身份查询，不允许恢复后调用协调模型。"""
        if natural_reopen:
            yield tool("find_user_id_by_email", {"email": "u1@example.com"})

    async def scenario():
        """关闭和重开真实检查点，核对转接记录、身份边界和实际对话归档。"""
        async with runtime_factory("first", script) as bundle:
            runtime, _, gateway, fake, child, archive = bundle
            await open_u1(runtime)
            first = await runtime.send_message("请直接转人工")
            assert first["reply"] == TRANSFER["message"] + "\n\n" + HANDOFF_SUFFIX
            assert first["transferred"] is True and first["tasks"] == []
            state = await runtime.snapshot()
            assert state.handoff["summary"] == TRANSFER["summary"]
            assert state.handoff["tasks"] == []
            followup = await runtime.send_message("我还想取消订单")
            assert followup["reply"] == HANDOFF_NOTICE and followup["rounds"] == 0
            assert len(fake.requests) == 1 and child.requests == []
            dialogue = archive.dialogue_messages("thread", "u1")
            assert dialogue[-1]["payload"]["content"] == HANDOFF_NOTICE
            events = [json.loads(line) for line in gateway.trace.path.read_text().splitlines()]
            handoffs = [event for event in events if event.get("kind") == "handoff"]
            assert any(event["attrs"]["user_message"] == "请直接转人工" for event in handoffs)
        async with runtime_factory("reopen", reopen_script) as bundle:
            runtime, _, _, fake, child, archive = bundle
            with pytest.raises(BusinessError, match="验证身份"):
                await runtime.snapshot()
            if natural_reopen:
                result = await runtime.receive_message("我的邮箱是 u1@example.com，继续办理")
            else:
                opened = await open_u1(runtime)
                assert opened["transferred"] is True
                result = await runtime.send_message("继续办理")
            assert result["reply"] == HANDOFF_NOTICE
            assert result["tasks"] == [] and result["transferred"] is True
            assert len(fake.requests) == int(natural_reopen) and child.requests == []
            assert (await runtime.snapshot()).handoff["summary"] == TRANSFER["summary"]
            assert (
                archive.dialogue_messages("thread", "u1")[-1]["payload"]["content"]
                == HANDOFF_NOTICE
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["business", "storage"])
def test_failed_prepared_rejection_does_not_publish_handoff(runtime_factory, monkeypatch, failure):
    """作废准备项失败时保留原状态与操作事实，不发布转接记录或成功话术。"""

    async def scenario():
        """在真实准备操作上注入业务或存储错误，核对线程仍可按原事实恢复。"""
        async with runtime_factory("reject-failure", prepare_script, child_script()) as bundle:
            runtime, coordinator, gateway = bundle[:3]
            await open_u1(runtime)
            first = await runtime.send_message("请取消订单 #W0000001")
            task = runtime.state.tasks.tasks[first["tasks"][0]["id"]]
            before_task = deepcopy(task.to_dict())
            before_reply = runtime.state.last_reply
            context = CallContext(runtime.state.session, "coordinator", "handoff-rejection")

            def failed_reject(*args, **kwargs):
                """只模拟拒绝操作失败，不改变真实后端的准备状态。"""
                if failure == "business":
                    raise BusinessError("准备项暂时无法作废", code="rejection_unavailable")
                raise OSError("业务存储暂不可写")

            monkeypatch.setattr(gateway, "reject", failed_reject)
            with pytest.raises(BusinessError if failure == "business" else OSError):
                coordinator._handoff(
                    runtime.state, context, TransferToHumanAgents(**TRANSFER), "请转人工"
                )
            assert runtime.state.handoff is None
            assert task.to_dict() == before_task
            assert runtime.state.last_reply == before_reply
            operation = gateway.get_operation(
                CallContext(
                    runtime.state.session, "coordinator", "inspect", task.id, task.revision
                ),
                task.operation_ids[0],
            )
            assert operation["status"] == "prepared"
            events = [json.loads(line) for line in gateway.trace.path.read_text().splitlines()]
            assert not any(event.get("kind") == "handoff" for event in events)
            assert HANDOFF_SUFFIX not in json.dumps(events, ensure_ascii=False)

    asyncio.run(scenario())


def test_unverified_handoff_stays_in_current_chat_without_reading_private_history(
    runtime_factory, monkeypatch
):
    """未验证用户可转人工，之后即使发送邮箱也不读旧历史、不调用模型或恢复线程。"""

    def script(ids):
        """首次请求只允许公开的转接工具。"""
        yield tool("transfer_to_human_agents", TRANSFER)

    async def scenario():
        """禁止检查点与档案读取，确认身份前转接只保留在本段聊天内。"""
        async with runtime_factory("anonymous", script) as bundle:
            runtime, _, _, fake, child, archive = bundle

            async def forbidden_checkpoint(*args, **kwargs):
                """未认证时任何旧检查点读取都令测试失败。"""
                raise AssertionError("身份验证前不能读检查点")

            def forbidden_archive(*args, **kwargs):
                """未认证时任何完整历史或摘要读取都令测试失败。"""
                raise AssertionError("身份验证前不能读档案")

            monkeypatch.setattr(runtime.graph, "aget_state", forbidden_checkpoint)
            monkeypatch.setattr(archive, "messages", forbidden_archive)
            first = await runtime.receive_message("请给我转人工，不想提供身份")
            assert first["reply"].endswith(HANDOFF_SUFFIX)
            assert {item["function"]["name"] for item in fake.requests[0]["tools"]} >= {
                "transfer_to_human_agents",
                "find_user_id_by_email",
            }
            next_result = await runtime.receive_message("我的邮箱是 u1@example.com")
            assert next_result["reply"] == HANDOFF_NOTICE and next_result["rounds"] == 0
            assert len(fake.requests) == 1 and child.requests == []
            assert runtime._session is None and runtime._intake.session.user_id is None
            assert runtime._intake.handoff is not None

    asyncio.run(scenario())


def test_actionable_pending_task_can_be_transferred_without_dispatch(runtime_factory):
    """有可推进任务时仍允许转接，未办理的任务成为终态且不能经模型更新恢复。"""

    def script(ids):
        """只建任务，不执行子 Agent，然后交给人工。"""
        yield next(prepare_script(ids))
        yield tool("transfer_to_human_agents", TRANSFER)

    async def scenario():
        """以真实检查点核对 transferred 的清理、投影和任务变更终态拦截。"""
        async with runtime_factory("pending", script) as bundle:
            runtime, _, gateway, _, child = bundle[:5]
            await open_u1(runtime)
            result = await runtime.send_message("取消订单，另外帮我转人工")
            task = (await runtime.snapshot()).tasks.tasks[result["tasks"][0]["id"]]
            assert task.status == "transferred" and task.reason == "已转人工处理"
            assert task.missing == [] and task.note == "" and child.requests == []
            assert set(task_view(task.to_dict())) == {
                "id",
                "action",
                "order_id",
                "status",
                "reason",
                "reason_internal",
            }
            with pytest.raises(BusinessError) as caught:
                runtime.state.tasks.apply(
                    [TaskChange(operation="cancel", task_id=task.id, reason="不要了")],
                    gateway,
                    CallContext(runtime.state.session, "coordinator", "attempt-update"),
                )
            assert caught.value.code == "task_finalized"
            reconcile_restored_tasks(
                runtime.state, gateway, CallContext(runtime.state.session, "coordinator", "restore")
            )
            assert runtime.state.tasks.tasks[task.id].status == "transferred"

    asyncio.run(scenario())


@pytest.mark.parametrize("decision", ["unrelated", "confirm"])
def test_display_requires_complete_plan_before_handoff_and_cleans_prepared_order(
    runtime_factory, decision
):
    """有效旧卡片先处理当前原话，未确认准备项作废；明确确认的提交先核验再转接。"""

    def script(ids):
        """先真实展示，再尝试越过计划检查，收到拒绝后结束计划并转人工。"""
        yield from prepare_script(ids)
        yield tool("transfer_to_human_agents", TRANSFER)
        yield tool("complete_plan", {})
        yield tool("transfer_to_human_agents", TRANSFER)

    async def scenario():
        """核对真实订单状态、准备占用释放、独立确认以及工具拒绝反馈。"""
        message = "确认，然后转人工" if decision == "confirm" else "先别提交，转人工"
        async with runtime_factory(
            "prepared", script, child_script(), confirmation_decisions={message: decision}
        ) as bundle:
            runtime, _, gateway, fake = bundle[:4]
            await open_u1(runtime)
            first = await runtime.send_message("取消订单 #W0000001")
            operation_id = first["displayed"][0]["operation_id"]
            result = await runtime.send_message(message)
            task = result["tasks"][0]
            context = CallContext(runtime.state.session, "coordinator", "check", task["id"], 1)
            operation = gateway.get_operation(context, operation_id)
            assert operation["status"] == ("committed" if decision == "confirm" else "rejected")
            assert task["status"] == ("done" if decision == "confirm" else "transferred")
            if decision == "confirm":
                assert task["facts"][-1]["verification"]["verified"] is True
            else:
                prepared = gateway.backend.prepare(
                    "u1", task["action"], operation["args"], "new-human-request"
                )
                assert prepared["status"] == "prepared"
            feedback = [
                json.loads(message["content"])
                for request in fake.requests
                for message in request["messages"]
                if message["role"] == "tool" and "先提出所有任务修改" in message["content"]
            ]
            assert any("再转人工" in item["reason"] for item in feedback)
            assert result["displayed"] == [] and runtime.state.last_display == []
            assert result["reply"].endswith(HANDOFF_SUFFIX)

    asyncio.run(scenario())


@pytest.mark.parametrize("verification", ["success", "failure", "unknown"])
def test_handoff_reconciles_committed_operations_without_overwriting_unresolved_facts(
    runtime_factory, monkeypatch, verification
):
    """提交已成功但检查点尚未更新时先核验，失败或未知保留业务事实而不标 transferred。"""

    def script(ids):
        """此用例直接检验代码转接入口，不消费任何模型输出。"""
        yield from ()

    async def scenario():
        """构造真实已提交操作和落后任务快照，交接后核对核验与终态保护。"""
        async with runtime_factory("committed", script) as bundle:
            runtime, coordinator, gateway = bundle[:3]
            await open_u1(runtime)
            task = Task(
                "interrupted-task",
                "order_service",
                "cancel_pending_order",
                "取消订单",
                order_id="#W0000001",
                status="running",
                missing=["旧缺口"],
                note="旧备注",
            )
            runtime.state.tasks.tasks[task.id] = task
            operation = gateway.backend.prepare(
                "u1",
                task.action,
                {"order_id": task.order_id, "reason": "no longer needed"},
                request_key(task.id, task.revision, task.action),
            )
            gateway.backend.commit("u1", operation["operation_id"], operation["args"])
            context = CallContext(runtime.state.session, "coordinator", "handoff")
            if verification == "failure":
                actual_verify = gateway.verify_operation

                def failed_verify(*args, **kwargs):
                    """保留真实提交及读取对象，只将本次业务核验结论模拟为失败。"""
                    return actual_verify(*args, **kwargs) | {
                        "verified": False,
                        "reason": "字段不匹配",
                    }

                monkeypatch.setattr(gateway, "verify_operation", failed_verify)
            elif verification == "unknown":

                def unknown_verify(*args, **kwargs):
                    """模拟已提交结果暂时无法完成业务核验。"""
                    raise BusinessError("核验结果暂不可用", code="verification_unavailable")

                monkeypatch.setattr(gateway, "verify_operation", unknown_verify)
            coordinator._handoff(
                runtime.state, context, TransferToHumanAgents(**TRANSFER), "转人工"
            )
            assert (
                task.status
                == {"success": "done", "failure": "failed", "unknown": "needs_verification"}[
                    verification
                ]
            )
            assert task.status != "transferred"
            assert task.operation_ids == [operation["operation_id"]]
            assert task.actions[0]["result"]["status"] == "committed"
            if verification != "unknown":
                assert task.facts[-1]["verification"]["verified"] is (verification == "success")
            assert runtime.state.handoff["tasks"][0]["status"] == task.status

    asyncio.run(scenario())


@pytest.mark.parametrize("status", ["needs_verification", "failed"])
def test_handoff_restore_keeps_unresolved_commits_without_verifying_again(
    runtime_factory, monkeypatch, status
):
    """已转人工的未决提交从真实检查点恢复后保持原状态和事实，不再核验或调用模型。"""

    def script(ids):
        """此线程只通过代码构造已转接断点，不允许模型继续办理。"""
        yield from ()

    async def scenario():
        """保存含未决提交的转接检查点，重开后确认仅清除旧授权与业务缓存。"""
        async with runtime_factory("unresolved-handoff", script) as bundle:
            runtime, _, gateway = bundle[:3]
            await open_u1(runtime)
            task = Task(
                "unknown-submit",
                "order_service",
                "cancel_pending_order",
                "取消订单",
                order_id="#W0000001",
                status=status,
            )
            operation = gateway.backend.prepare(
                "u1",
                task.action,
                {"order_id": task.order_id, "reason": "no longer needed"},
                request_key(task.id, task.revision, task.action),
            )
            committed = gateway.backend.commit("u1", operation["operation_id"], operation["args"])
            task.operation_ids = [operation["operation_id"]]
            task.actions = [{"kind": "commit", "result": committed}]
            task.facts = [{"verification": {"verified": False, "reason": "尚需人工核对"}}]
            task.reason = "尚需人工核对"
            runtime.state.tasks.tasks[task.id] = task
            runtime.state.handoff = {
                "summary": "提交结果需要人工继续核对",
                "message": TRANSFER["message"],
                "turn": 1,
                "tasks": runtime.state.tasks.snapshot(),
            }
            runtime.state.last_display = [{"operation_id": operation["operation_id"]}]
            runtime.state.last_reply = "旧回复"
            runtime.state.business_data = {"order:old": {"result": "旧业务数据"}}
            original_tasks = runtime.state.tasks.snapshot()
            original_handoff = deepcopy(runtime.state.handoff)
            await runtime.graph.aupdate_state(
                runtime._config, {"conversation": _snapshot(runtime.state)}
            )
        async with runtime_factory("restored-handoff", script) as bundle:
            runtime, _, gateway, fake, child = bundle[:5]

            def forbidden_verification(*args, **kwargs):
                """人工已经接手的线程不能由 Agent 再次读取或核验操作。"""
                raise AssertionError("转接后恢复不能推进业务对账")

            monkeypatch.setattr(gateway, "find_operation", forbidden_verification)
            monkeypatch.setattr(gateway, "verify_operation", forbidden_verification)
            await open_u1(runtime)
            restored = await runtime.snapshot()
            assert restored.tasks.snapshot() == original_tasks
            assert restored.handoff == original_handoff
            assert restored.last_display == [] and restored.last_reply == ""
            assert restored.business_data == {}
            result = await runtime.send_message("继续办理")
            assert result["reply"] == HANDOFF_NOTICE and result["rounds"] == 0
            assert result["tasks"] == original_tasks
            assert fake.requests == [] and child.requests == []

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["business", "storage"])
def test_multi_task_handoff_publishes_terminal_state_only_after_all_rejections(
    runtime_factory, monkeypatch, failure
):
    """后项作废失败时不提前交接任何任务，前项真实作废事实仍可供恢复对账。"""

    def script(ids):
        """本项直接构造真实准备操作，不消费模型响应。"""
        yield from ()

    async def scenario():
        """准备两张订单，先成功作废第一项再让第二项失败，核对部分副作用可恢复。"""
        async with runtime_factory("partial-rejection", script) as bundle:
            runtime, coordinator, gateway = bundle[:3]
            await open_u1(runtime)
            prepared = []
            for index, order_id in enumerate(("#W0000001", "#W0000004"), start=1):
                task = Task(
                    f"handoff-{index}",
                    "order_service",
                    "cancel_pending_order",
                    "取消订单",
                    order_id=order_id,
                    status="pending_confirm",
                )
                operation = gateway.backend.prepare(
                    "u1",
                    task.action,
                    {"order_id": order_id, "reason": "no longer needed"},
                    request_key(task.id, task.revision, task.action),
                )
                task.operation_ids = [operation["operation_id"]]
                task.actions = [{"kind": "prepare", "result": deepcopy(operation)}]
                runtime.state.tasks.tasks[task.id] = task
                prepared.append(operation)
            original_reject = gateway.reject

            def reject_only_first(context, operation_id, reason):
                """保留第一项真实作废，只在第二项操作抛出指定异常。"""
                if operation_id == prepared[1]["operation_id"]:
                    if failure == "business":
                        raise BusinessError("第二项暂时不能作废", code="rejection_unavailable")
                    raise OSError("第二项业务存储不可写")
                return original_reject(context, operation_id, reason)

            with monkeypatch.context() as patch:
                patch.setattr(gateway, "reject", reject_only_first)
                with pytest.raises(BusinessError if failure == "business" else OSError):
                    coordinator._handoff(
                        runtime.state,
                        CallContext(runtime.state.session, "coordinator", "partial-handoff"),
                        TransferToHumanAgents(**TRANSFER),
                        "两单都转人工",
                    )
            tasks = list(runtime.state.tasks.tasks.values())
            assert runtime.state.handoff is None
            assert [task.status for task in tasks] == ["pending_confirm", "pending_confirm"]
            assert tasks[0].actions[-1]["kind"] == "reject"
            assert tasks[0].actions[-1]["result"]["status"] == "rejected"
            assert tasks[1].actions[-1]["kind"] == "prepare"
            for task, expected in zip(tasks, ("rejected", "prepared"), strict=True):
                operation = gateway.get_operation(
                    CallContext(runtime.state.session, "coordinator", "inspect", task.id, 1),
                    task.operation_ids[0],
                )
                assert operation["status"] == expected
            events = [json.loads(line) for line in gateway.trace.path.read_text().splitlines()]
            assert not any(event.get("kind") == "handoff" for event in events)
            assert HANDOFF_SUFFIX not in json.dumps(events, ensure_ascii=False)
            reconcile_restored_tasks(
                runtime.state,
                gateway,
                CallContext(runtime.state.session, "coordinator", "recover-partial-handoff"),
            )
            assert [task.status for task in tasks] == ["pending", "pending_confirm"]
            assert any(action["result"]["status"] == "rejected" for action in tasks[0].actions)

    asyncio.run(scenario())
