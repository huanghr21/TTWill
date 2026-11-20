"""用真实政策和假模型验证分层接入、Skill 门控与部分商品退货。"""

import asyncio
import json
from pathlib import Path

from ttwill.agents import build_registry
from ttwill.backend import RetailBackend
from ttwill.bench.policy import extract_policy
from ttwill.bench.retail import load_retail_bundle
from ttwill.config import AppConfig, LLMConfig, ModelConfig
from ttwill.core import DispatchTask, SubAgentRunner
from ttwill.core.coordinator import ConversationState, Coordinator
from ttwill.gateway import SessionContext, ToolGateway
from ttwill.gateway.skills import SkillCatalog
from ttwill.llm import FakeModel, LLMClient
from ttwill.tracing import Trace

ROOT = Path(__file__).resolve().parents[2]


def tool_response(name: str, args: dict) -> dict:
    """构造一次假模型工具响应，参数按真实接口序列化。

    Args:
        name: 要调用的工具名称。
        args: 本次工具参数。

    Returns:
        统一调用层接受的单工具 Chat Completions 响应。
    """
    return {
        "model": "fake",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-policy",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                    ],
                },
                "finish_reason": "stop",
            }
        ],
    }


def test_real_policy_keeps_child_skill_gate_and_allows_partial_return(
    tmp_path: Path, backend: RetailBackend
) -> None:
    """子 Agent 不再看到通用 yes 条款，仍须加载动作原文才能准备单件退货。"""
    policy = load_retail_bundle(ROOT / "data" / "source").policy
    sections, exclusions = extract_policy(policy)
    skills = SkillCatalog(ROOT / "skills", sections, exclusions)
    trace = Trace(tmp_path / "runs", "policy-session")
    gateway = ToolGateway(backend, trace, skills)
    args = {"order_id": "#W0000002", "item_ids": ["a"], "payment_method_id": "card"}
    fake = FakeModel(
        [
            tool_response("return_delivered_order_items", args),
            tool_response("get_order_details", {"order_id": "#W0000002"}),
            tool_response("load_skill", {"name": "return_delivered_order"}),
            tool_response("return_delivered_order_items", args),
            tool_response("finish", {"missing": [], "note": "仅退衬衫，保留鞋。"}),
        ]
    )
    config = AppConfig(
        tmp_path, tmp_path / "runs", LLMConfig(1, 0, 0), {"flash": ModelConfig("fake")}
    )
    runner = SubAgentRunner(
        build_registry(skills), gateway, LLMClient(config, trace, fake), max_steps=5
    )
    before = backend.export_snapshot()

    result = asyncio.run(
        runner.run(
            SessionContext("policy-session", "u1"),
            "after_sales",
            DispatchTask("partial-return", "只退订单 #W0000002 的衬衫，保留鞋。", is_write=True),
        )
    )

    initial = fake.requests[0]["messages"][0]["content"]
    assert skills.common_policy in initial
    assert "explicit user confirmation (yes)" not in initial
    assert "## Return delivered order" not in initial
    loaded = json.loads(fake.requests[3]["messages"][-1]["content"])
    assert sections["Return delivered order"] in loaded["content"]
    assert gateway.records[0]["error_code"] == "skill_required"
    assert result["status"] == "need_confirm"
    assert len(result["pending_confirmation"]) == 1
    operation_id = result["pending_confirmation"][0]["operation_id"]
    operation = backend.get_operation("u1", operation_id=operation_id)
    assert operation["status"] == "prepared"
    assert operation["args"] == args
    assert backend.export_snapshot() == before


def test_actual_coordinator_request_contains_complete_policy_and_code_authorization(
    tmp_path: Path, backend: RetailBackend
) -> None:
    """真实协调请求常驻完整政策，并明确区分信息核对与卡片提交授权。"""
    policy = load_retail_bundle(ROOT / "data" / "source").policy
    sections, exclusions = extract_policy(policy)
    skills = SkillCatalog(ROOT / "skills", sections, exclusions)
    trace = Trace(tmp_path / "runs", "coordinator-policy")
    gateway = ToolGateway(backend, trace, skills)
    config = AppConfig(
        tmp_path, tmp_path / "runs", LLMConfig(1, 0, 0), {"flash": ModelConfig("fake")}
    )
    message = "可以只退指定商品；请告知要退的商品和退款去向。"
    fake = FakeModel([tool_response("reply", {"message": message})])
    child_fake = FakeModel([])
    runner = SubAgentRunner(
        build_registry(skills), gateway, LLMClient(config, trace, child_fake), max_steps=5
    )
    coordinator = Coordinator(gateway, runner, LLMClient(config, trace, fake), max_rounds=2)
    state = ConversationState(SessionContext("coordinator-policy", "u1"))

    result = asyncio.run(coordinator.handle_turn(state, "能否只退订单里的一件商品？"))

    assert result["reply"] == message
    assert len(fake.requests) == 1
    system = fake.requests[0]["messages"][0]["content"]
    assert skills.full_policy in system
    assert "explicit user confirmation (yes)" not in system
    for name, content in sections.items():
        if name == "Retail agent policy":
            continue
        assert content in system
    for explanation in (
        "确认卡片是唯一的办理授权入口",
        "不要在正文另行征求提交授权",
        "办理信息齐全后立即建立任务、分派准备",
        "user needs to confirm the order id / items / reason 是核对办理信息",
        "可以在正文中澄清；After user confirmation 指对代码卡片的确认",
        "改口、操作过期或跨会话恢复后必须重新展示卡片、重新确认",
    ):
        assert explanation in system
    assert "按订单汇总完整的商品清单" in system
    assert "准备整单所需" not in system
    assert child_fake.requests == []
