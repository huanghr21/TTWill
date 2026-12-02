"""为 A 组与 D − 确认消融提供开放提交/拒绝工具的业务网关包装。"""

from copy import deepcopy
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ttwill.backend import BusinessError
from ttwill.core.coordinator import HANDOFF_SUFFIX, TransferToHumanAgents
from ttwill.gateway import (
    IDENTITY_TOOLS,
    PROFILE_TOOLS,
    READ_TOOLS,
    WRITE_TOOLS,
    CallContext,
    SessionContext,
    ToolGateway,
)


class CommitOperation(BaseModel):
    """在取得用户明确确认后，提交一个已准备的写操作。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    operation_id: str = Field(min_length=1, description="此前准备写操作返回的操作 ID")


class RejectOperation(BaseModel):
    """撤销或作废一个不再需要的待提交写操作，释放订单占用。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    operation_id: str = Field(min_length=1, description="要作废的待提交操作 ID")
    reason: str = Field(min_length=1, description="作废或取消该待提交操作的原因")

    @field_validator("reason")
    @classmethod
    def nonempty_reason(cls, value: str) -> str:
        """拒绝空白原因。"""
        if not value.strip():
            raise ValueError("作废原因须包含非空白字符")
        return value


def tool_schema(name: str, model: type[BaseModel]) -> dict[str, Any]:
    """将 Pydantic 参数模型转为 Chat Completions 函数工具定义。"""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": (model.__doc__ or "").strip(),
            "parameters": model.model_json_schema(),
        },
    }


class OpenToolGateway:
    """在复用 ToolGateway 业务后端与 Skill 门控的前提下，向模型开放显式提交工具。

    用于 A 组单 Agent 工具循环：不提供任务状态或代码确认护栏，写操作仍须先
    `load_skill` 并调用写工具准备，取得用户明确确认后再由模型自行调用
    `commit_operation` 提交。
    """

    def __init__(self, gateway: ToolGateway) -> None:
        """包装已绑定后端、轨迹与完整政策 Skill 目录的 ToolGateway。"""
        self.gateway = gateway
        self._prepared_contexts: dict[str, tuple[str, int]] = {}

    def schemas(self, session: SessionContext, instance_id: str) -> list[dict[str, Any]]:
        """返回当前身份状态下模型可见的全部工具定义（含提交、拒绝与转人工）。"""
        context = CallContext(session, "single_agent", instance_id)
        tools = self.gateway.schemas(context)
        if session.user_id is not None:
            tools.append(tool_schema("commit_operation", CommitOperation))
            tools.append(tool_schema("reject_operation", RejectOperation))
        tools.append(tool_schema("transfer_to_human_agents", TransferToHumanAgents))
        return tools

    def call(
        self,
        session: SessionContext,
        instance_id: str,
        name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any] | list[dict[str, Any]] | str:
        """执行一次单 Agent 工具调用，含身份、读写、Skill 加载与显式提交/拒绝。

        Args:
            session: 当前会话的身份上下文。
            instance_id: 当前会话或轮次使用的实例 ID（用于 Skill 门控）。
            name: 模型选择的工具名称。
            arguments: 已解析为字典的工具参数。

        Returns:
            工具执行结果；写准备操作额外附带 `summary` 可读摘要，便于模型向用户核对详情。

        Raises:
            BusinessError: 身份、Skill 门控、参数或业务规则不满足要求。
            ValueError: 提交/拒绝或转人工参数无效。
        """
        if name == "commit_operation":
            payload = CommitOperation.model_validate(arguments)
            task_id, revision = self._prepared_contexts.get(
                payload.operation_id, (f"open-{payload.operation_id}", 1)
            )
            context = CallContext(
                session, "single_agent", instance_id, task_id=task_id, revision=revision
            )
            operation = self.gateway.get_operation(context, payload.operation_id)
            if operation["status"] != "prepared":
                raise BusinessError(
                    f"操作 {payload.operation_id} 当前状态为 {operation['status']}，不能提交",
                    code="operation_not_prepared",
                )
            return self.gateway.commit(context, payload.operation_id, deepcopy(operation["args"]))

        if name == "reject_operation":
            payload = RejectOperation.model_validate(arguments)
            task_id, revision = self._prepared_contexts.get(
                payload.operation_id, (f"open-{payload.operation_id}", 1)
            )
            context = CallContext(
                session, "single_agent", instance_id, task_id=task_id, revision=revision
            )
            return self.gateway.reject(context, payload.operation_id, payload.reason)

        if name == "transfer_to_human_agents":
            proposal = TransferToHumanAgents.model_validate(arguments)
            record = {
                "summary": proposal.summary,
                "message": proposal.message,
                "reply": proposal.message + "\n\n" + HANDOFF_SUFFIX,
            }
            with self.gateway.trace.span("handoff", "transfer_to_human_agents", attrs=record):
                pass
            return {"transferred": True, "reply": record["reply"], "summary": proposal.summary}

        if name in WRITE_TOOLS:
            task_id = f"a-{uuid4().hex[:8]}"
            revision = 1
            context = CallContext(
                session, "single_agent", instance_id, task_id=task_id, revision=revision
            )
            result = self.gateway.call(context, name, arguments)
            operation_id = result["operation_id"]
            self._prepared_contexts[operation_id] = (task_id, revision)
            summary = self.gateway.operation_content(context, result)
            return {**result, "summary": summary}

        if name in IDENTITY_TOOLS | READ_TOOLS | PROFILE_TOOLS | {"load_skill"}:
            context = CallContext(session, "single_agent", instance_id)
            return self.gateway.call(context, name, arguments)

        raise BusinessError(f"未知工具：{name}", code="unknown_tool")
