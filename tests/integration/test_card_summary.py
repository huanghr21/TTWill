"""用真实检查点验证新办理摘要的展示绑定、确认提交与旧格式恢复。"""

import asyncio
import json

import pytest
from test_runtime import child_script, followup_script, open_u1, prepare_script, tool
from test_runtime import runtime_factory as runtime_factory

from ttwill.gateway import BusinessError, CallContext


def test_summary_content_is_exact_authorization_input_and_full_preview_is_committed(
    runtime_factory, backend
) -> None:
    """用户授权读取实际摘要，提交和核验仍使用未裁剪的完整后端预览。"""

    def script(ids):
        """先准备并展示，再按下一轮真实用户确认结束计划和回复。"""
        yield from prepare_script(ids, message="请核对本次取消订单申请。")
        yield from followup_script(ids)

    async def scenario():
        """走通真实准备、卡片展示、判定器授权、提交和核验，不调用模型服务。"""
        async with runtime_factory("summary-binding", script, child_script()) as bundle:
            runtime, coordinator, gateway = bundle[:3]
            await open_u1(runtime)
            first = await runtime.send_message("请取消订单 #W0000001")
            shown = first["displayed"][0]
            context = CallContext(runtime.state.session, "coordinator", "summary-check")
            operation = gateway.get_operation(context, shown["operation_id"])
            assert shown["content"] == gateway.operation_content(context, operation)
            assert shown["content"] in first["reply"]
            assert shown["content"].startswith("请确认：取消订单（订单 #W0000001）")
            assert "整单商品：衬衫 蓝（¥20.00）" in shown["content"]
            assert "退款：¥60.00，退至信用卡（Visa 尾号 1234）" in shown["content"]
            assert shown["args"] == operation["args"]
            assert shown["preview"] == operation["preview"]
            assert backend.export_snapshot()["orders"]["#W0000001"]["status"] == "pending"
            assert not any(record["kind"] == "commit" for record in gateway.records)

            second = await runtime.send_message("确认")

            assert second["tasks"][0]["status"] == "done"
            assert second["displayed"] == []
            committed = gateway.get_operation(context, shown["operation_id"])
            assert committed["result"] == shown["preview"]
            assert committed["args"] == shown["args"]
            assert backend.export_snapshot()["orders"]["#W0000001"] == shown["preview"]
            request = coordinator.judge.llm.backend.requests[0]
            payload = json.loads(request["messages"][-1]["content"])
            assert payload["assistant_reply"] == first["reply"]
            assert payload["displayed"] == [
                {"operation_id": shown["operation_id"], "content": shown["content"]}
            ]
            assert any(
                record["kind"] == "verification" and record["status"] == "verified"
                for record in gateway.records
            )

    asyncio.run(scenario())


def test_old_card_checkpoint_requires_identity_and_new_summary_before_confirmation(
    runtime_factory, backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """旧格式卡片恢复后先重验身份并重新展示，旧确认不能直接授权新摘要。"""
    old_content = "待确认：取消订单\n订单：#W0000001\n支付方式：card\n金额：60.0"

    def resumed_script(ids):
        """第一轮重展新摘要，只有下一轮独立确认后才允许提交。"""
        yield tool("complete_plan", {})
        yield tool("reply", {"message": "请重新核对本次办理摘要。"})
        yield from followup_script(ids)

    async def scenario():
        """保存旧卡片格式的真实检查点，再用当前网关恢复相同后端准备记录。"""
        async with runtime_factory("old-card", prepare_script, child_script()) as bundle:
            runtime, _, gateway = bundle[:3]
            await open_u1(runtime)

            def old_formatter(context: CallContext, operation: dict) -> str:
                """模拟已上线的旧文字格式，后端准备记录仍由真实网关保存。"""
                return old_content

            monkeypatch.setattr(gateway, "operation_content", old_formatter)
            first = await runtime.send_message("请取消订单 #W0000001")
            operation_id = first["displayed"][0]["operation_id"]
            original_preview = first["displayed"][0]["preview"]
            assert first["displayed"][0]["content"] == old_content
        async with runtime_factory("new-card", resumed_script) as bundle:
            runtime, coordinator, gateway, _, child = bundle[:5]
            with pytest.raises(BusinessError, match="验证身份"):
                await runtime.snapshot()
            await open_u1(runtime)
            state = await runtime.snapshot()
            assert state.last_display == [] and state.last_reply == ""
            restored = await runtime.send_message("确认")
            assert restored["confirmation_results"] == []
            assert restored["tasks"][0]["status"] == "pending_confirm"
            shown = restored["displayed"][0]
            assert shown["operation_id"] == operation_id and shown["preview"] == original_preview
            assert shown["content"].startswith("请确认：取消订单（订单 #W0000001）")
            assert (
                old_content not in restored["reply"] and "支付方式：card" not in restored["reply"]
            )
            assert backend.export_snapshot()["orders"]["#W0000001"]["status"] == "pending"
            assert coordinator.judge.llm.backend.requests == [] and child.requests == []

            result = await runtime.send_message("确认")

            assert result["tasks"][0]["status"] == "done"
            assert backend.export_snapshot()["orders"]["#W0000001"] == original_preview
            payload = json.loads(
                coordinator.judge.llm.backend.requests[0]["messages"][-1]["content"]
            )
            assert payload["displayed"][0]["content"] == shown["content"]
            assert old_content not in payload["assistant_reply"]

    asyncio.run(scenario())
