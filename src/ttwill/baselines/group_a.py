"""A 组基线：单 Agent 工具循环（无显式任务状态，无代码确认/回复护栏，靠政策约束确认）。"""

import json
from copy import deepcopy
from typing import Any
from uuid import uuid4

from ttwill.backend import BusinessError
from ttwill.baselines.open_gateway import OpenToolGateway
from ttwill.core.coordinator import HANDOFF_NOTICE, STOP_NOTICE
from ttwill.gateway import SessionContext, ToolGateway
from ttwill.llm import LLMClient
from ttwill.llm.types import LLMError


def _message_chars(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
    """估算当前模型请求的紧凑 JSON 字符数，避免长对话超过预算。"""
    payload = {"messages": messages, "tools": tools}
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


class GroupARuntime:
    """实现实验 A 组：单 Agent ReAct 工具循环，开放显式提交工具并保留确认政策原文。"""

    def __init__(
        self,
        gateway: ToolGateway,
        llm: LLMClient,
        *,
        thread_id: str,
        model_tier: str = "flash",
        max_steps: int = 16,
        max_chars: int = 64000,
    ) -> None:
        """初始化 A 组会话运行时。

        Args:
            gateway: 已加载保留确认条款政策的 ToolGateway。
            llm: 统一模型调用层（与其余实验组使用相同模型与参数）。
            thread_id: 本次对话线程标识。
            model_tier: Agent 使用的模型档位，默认 flash。
            max_steps: 每条用户消息允许的最大模型决策步数（按响应计数）。
            max_chars: 消息与工具定义的字符预算上限，超出时裁剪最早历史。
        """
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("A 组步数上限必须为正整数")
        self.gateway = gateway
        self.open_gateway = OpenToolGateway(gateway)
        self.llm = llm
        self.thread_id = thread_id
        self.model_tier = model_tier
        self.max_steps = max_steps
        self.max_chars = max_chars
        self.session = SessionContext(gateway.trace.session_id)
        self._instance_id = uuid4().hex
        self._handoff: dict[str, Any] | None = None
        self._turn = 0
        self._history: list[dict[str, Any]] = [{"role": "system", "content": self._system_prompt()}]

    def _system_prompt(self) -> str:
        """构造 A 组系统提示：完整通用政策 + 全量 Skill 目录 + 两阶段写入说明。"""
        catalog = self.gateway.skills.catalog("single_agent")
        return (
            "你是面向买家的多品类电商客服 Agent，负责理解用户的全部诉求、"
            "查询业务数据并按政策办理业务。\n"
            "工作方式与工具规则：\n"
            "1. 在查询订单或办理任何业务前，必须先通过邮箱或姓名+邮编验证用户身份；"
            "每次会话只服务一位用户。身份验证后可直接调用 get_user_details 查看用户资料与"
            "名下订单列表，再用 get_order_details 与 get_product_details 定位订单与商品规格。\n"
            "2. 所有写操作（取消、修改待发货订单、修改默认地址、退货、换货）采用两阶段办理：\n"
            "   - 第一步：先调用 load_skill 加载对应动作的 Skill 阅读政策与要点，"
            "再调用写工具准备操作（prepare），"
            "此时不会立即改动数据库，工具会返回 operation_id 与操作摘要。\n"
            "   - 第二步：按下方政策要求，向用户清楚列出所有待办理操作的详情"
            "（含订单号、商品/规格、金额/差价、支付/退款方式等），"
            "在取得用户明确同意（yes / 确认）之后，再调用 commit_operation(operation_id) 提交。\n"
            "   - 若用户改口或取消，请调用 reject_operation(operation_id, reason) 作废旧操作。\n"
            "3. 如事项超出系统支持范围或用户明确要求人工客服，调用 transfer_to_human_agents。\n"
            "4. 请用自然、清晰的中文回复用户，不要在回复中暴露内部 JSON 或工具字段名。\n\n"
            + self.gateway.skills.common_policy
            + "\n可用 Skill 目录（调用对应写工具前须先 load_skill）：\n"
            + json.dumps(catalog, ensure_ascii=False)
        )

    def _bounded_messages(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """在超出字符预算时保留系统提示与最近若干消息，防止上下文溢出。"""
        messages = deepcopy(self._history)
        while len(messages) > 3 and _message_chars(messages, tools) > self.max_chars:
            # 找到第二条用户消息的位置，整段移除最早的一轮对话（避免留下孤立的 tool 消息）。
            next_user = next(
                (i for i in range(2, len(messages)) if messages[i].get("role") == "user"),
                None,
            )
            if next_user is None:
                break
            del messages[1:next_user]
        return messages

    async def receive_message(self, user_message: str) -> dict[str, Any]:
        """处理一条真实用户消息并运行单 Agent 工具循环直到回复或达到步数上限。"""
        if not isinstance(user_message, str) or not user_message.strip():
            raise ValueError("用户消息不能为空")
        self._turn += 1
        with self.gateway.trace.span("turn", "处理用户消息（A 组）", turn=self._turn):
            with self.gateway.trace.span("baseline_a", "单 Agent 工具循环"):
                if self._handoff is not None:
                    self._history.append({"role": "user", "content": user_message})
                    self._history.append({"role": "assistant", "content": HANDOFF_NOTICE})
                    with self.gateway.trace.span(
                        "reply", "回复用户", attrs={"content": HANDOFF_NOTICE, "displayed": []}
                    ):
                        pass
                    return {"reply": HANDOFF_NOTICE, "transferred": True, "rounds": 0}

                self._history.append({"role": "user", "content": user_message})
                steps = 0
                while steps < self.max_steps:
                    steps += 1
                    tools = self.open_gateway.schemas(self.session, self._instance_id)
                    try:
                        response = await self.llm.complete(
                            self.model_tier,
                            self._bounded_messages(tools),
                            tools=tools,
                        )
                    except (LLMError, TimeoutError):
                        self._history.append({"role": "assistant", "content": STOP_NOTICE})
                        with self.gateway.trace.span(
                            "reply", "回复用户", attrs={"content": STOP_NOTICE, "displayed": []}
                        ):
                            pass
                        return {"reply": STOP_NOTICE, "rounds": steps}

                    message = deepcopy(response.message)
                    calls = message.get("tool_calls") or []
                    text = (message.get("content") or "").strip()

                    if not calls:
                        reply_text = text or STOP_NOTICE
                        self._history.append({"role": "assistant", "content": reply_text})
                        with self.gateway.trace.span(
                            "reply", "回复用户", attrs={"content": reply_text, "displayed": []}
                        ):
                            pass
                        return {"reply": reply_text, "rounds": steps}

                    self._history.append(message)
                    handoff_reply: str | None = None
                    for call in calls:
                        call_name = call["function"]["name"]
                        try:
                            arguments = json.loads(call["function"]["arguments"])
                            if not isinstance(arguments, dict):
                                raise ValueError("工具参数必须是 JSON 对象")
                            outcome = self.open_gateway.call(
                                self.session, self._instance_id, call_name, arguments
                            )
                            if call_name == "transfer_to_human_agents" and isinstance(
                                outcome, dict
                            ):
                                handoff_reply = outcome["reply"]
                                if text and text != arguments.get("message", "").strip():
                                    handoff_reply = f"{text}\n\n{handoff_reply}"
                                self._handoff = {"summary": outcome.get("summary", "")}
                        except (BusinessError, ValueError) as exc:
                            outcome = {
                                "error": getattr(exc, "code", "invalid_tool_call"),
                                "reason": str(exc),
                            }
                        self._history.append(
                            {
                                "role": "tool",
                                "tool_call_id": call["id"],
                                "content": json.dumps(outcome, ensure_ascii=False),
                            }
                        )
                    if handoff_reply is not None:
                        self._history.append({"role": "assistant", "content": handoff_reply})
                        with self.gateway.trace.span(
                            "reply", "回复用户", attrs={"content": handoff_reply, "displayed": []}
                        ):
                            pass
                        return {"reply": handoff_reply, "transferred": True, "rounds": steps}

                with self.gateway.trace.span(
                    "guard",
                    "baseline_a_step_limit",
                    attrs={"allowed": False, "reason": f"A 组达到单轮步数上限 {self.max_steps}"},
                ) as span:
                    span.status = "blocked"
                self._history.append({"role": "assistant", "content": STOP_NOTICE})
                with self.gateway.trace.span(
                    "reply", "回复用户", attrs={"content": STOP_NOTICE, "displayed": []}
                ):
                    pass
                return {"reply": STOP_NOTICE, "rounds": steps}
