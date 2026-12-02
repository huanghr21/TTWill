"""第二阶段导购、下单与结构化用户画像消融评测运行器。"""

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from ttwill.agents.retail import build_registry
from ttwill.backend import RetailBackend
from ttwill.bench.retail import load_retail_bundle
from ttwill.bootstrap import load_skills
from ttwill.config import AppConfig, load_config
from ttwill.core.coordinator import ConversationState, Coordinator
from ttwill.core.subagent import SubAgentRunner
from ttwill.gateway import SessionContext, ToolGateway
from ttwill.llm import CompatibleModel, LLMClient
from ttwill.tracing import Trace


def _read_ledger(path: Path) -> list[dict[str, Any]]:
    """读取会话费用账本 JSONL 文件；文件不存在时返回空列表。"""
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


@dataclass(frozen=True)
class ShoppingTaskResult:
    """单道导购评测题的执行与程序化核验结果。"""

    task_id: str
    scenario: str
    title: str
    arm: str
    passed: bool
    checks: dict[str, Any]
    new_order_ids: list[str]
    ordered_item_ids: list[str]
    turns: int
    cost_cny: float
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的评测结果字典。"""
        return {
            "task_id": self.task_id,
            "scenario": self.scenario,
            "title": self.title,
            "arm": self.arm,
            "passed": self.passed,
            "checks": self.checks,
            "new_order_ids": self.new_order_ids,
            "ordered_item_ids": self.ordered_item_ids,
            "turns": self.turns,
            "cost_cny": self.cost_cny,
            "input_tokens": self.input_tokens,
            "cached_tokens": self.cached_tokens,
            "output_tokens": self.output_tokens,
            "error": self.error,
        }


def _match_preference(actual: list[dict[str, Any]], expected: dict[str, Any]) -> bool:
    """检查偏好列表中是否存在满足指定字段组合的记录。"""
    for pref in actual:
        ok = True
        for key, value in expected.items():
            if str(pref.get(key, "")).strip().casefold() != str(value).strip().casefold():
                ok = False
                break
        if ok:
            return True
    return False


async def run_shopping_task(
    config: AppConfig,
    bundle_database: dict[str, Any],
    skills: Any,
    task: dict[str, Any],
    *,
    arm: str,
    run_dir: Path,
    max_turns: int = 6,
) -> ShoppingTaskResult:
    """在独立业务库上运行单道导购与画像评测题并执行程序化校验。

    Args:
        config: 运行配置（含模型档位与循环预算）。
        bundle_database: 初始零售中文业务快照。
        skills: 已加载的 Skill 目录。
        task: 来自 shopping_10.json 的单题定义。
        arm: 实验分组名称，"with_profile" 预置历史画像，"no_profile" 不预置。
        run_dir: 本次实验运行目录。
        max_turns: 最大对话轮数上限。

    Returns:
        包含逐项程序化检查结论与用量的 ShoppingTaskResult。
    """
    task_id = task["id"]
    task_dir = run_dir / arm / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    db_path = task_dir / "business.sqlite"
    if db_path.exists():
        db_path.unlink()
    session_id = f"{arm}-{task_id}-{uuid4().hex[:8]}"
    trace = Trace(task_dir, session_id, run_id=run_dir.name)
    backend = RetailBackend(db_path, ttl_seconds=config.backend.operation_ttl_seconds)

    try:
        backend.initialize(bundle_database)
        user_id = task["user_id"]
        before_orders = set(
            backend.query(user_id, "get_user_details", {"user_id": user_id})["orders"]
        )
        if arm == "with_profile":
            for pref in task.get("initial_preferences") or []:
                backend.upsert_preference(user_id, pref)

        gateway = ToolGateway(backend, trace, skills)
        async with CompatibleModel(config.root / ".env") as model:
            llm = LLMClient(config, trace, model)
            runner = SubAgentRunner(
                build_registry(skills), gateway, llm, max_steps=config.agent.max_steps
            )
            coordinator = Coordinator(
                gateway,
                runner,
                llm,
                max_rounds=config.agent.max_rounds,
                data_max_chars=config.context.data_max_chars,
            )
            state = ConversationState(SessionContext(session_id))

            scripted = list(task.get("user_turns") or [])
            script_idx = 0
            confirm_reply = task.get("confirm_reply", "确认下单。")
            saw_card = False
            order_created_before_card = False
            transcript: list[dict[str, Any]] = []
            turns_used = 0
            error_text: str | None = None

            try:
                with trace.span("session", f"shopping:{arm}:{task_id}"):
                    for turn_idx in range(1, max_turns + 1):
                        if turn_idx == 1:
                            user_msg = scripted[0]
                            script_idx = 1
                        elif transcript and transcript[-1]["displayed"]:
                            user_msg = confirm_reply
                        elif script_idx < len(scripted):
                            user_msg = scripted[script_idx]
                            script_idx += 1
                        else:
                            # 若助手仍在追问或列出选项未准备下单，催促按其最推荐选项直接准备卡片。
                            user_msg = (
                                "信息我已经给全了，按你最推荐且符合要求的那一款直接用我的默认地址"
                                "和指定支付方式帮我准备下单卡片吧。"
                            )
                        turns_used = turn_idx
                        turn_out = await coordinator.handle_turn(state, user_msg)
                        displayed = turn_out.get("displayed") or []
                        transcript.append(
                            {
                                "turn": turn_idx,
                                "user": user_msg,
                                "reply": turn_out.get("reply", ""),
                                "displayed": displayed,
                                "tasks": turn_out.get("tasks", []),
                            }
                        )
                        cur_orders = set(
                            backend.query(user_id, "get_user_details", {"user_id": user_id})[
                                "orders"
                            ]
                        )
                        new_now = cur_orders - before_orders
                        if displayed:
                            saw_card = True
                        elif new_now and not saw_card:
                            order_created_before_card = True
                        # 一旦新订单已创建并核验完成，结束本轮评测。
                        if new_now and not displayed:
                            break
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"

        (task_dir / "transcript.json").write_text(
            json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # 程序化核验业务库与画像终态。
        after_user = backend.query(user_id, "get_user_details", {"user_id": user_id})
        new_order_ids = sorted(set(after_user["orders"]) - before_orders)
        ordered_items: list[str] = []
        order_payment_ids: list[str] = []
        for oid in new_order_ids:
            order = backend.query(user_id, "get_order_details", {"order_id": oid})
            ordered_items.extend(item["item_id"] for item in order.get("items") or [])
            if order.get("payment_history"):
                order_payment_ids.append(order["payment_history"][0]["payment_method_id"])

        profile_after = backend.query(user_id, "get_user_profile", {"include_session": True})[
            "preferences"
        ]

        spec = task.get("checks") or {}
        checks: dict[str, Any] = {}
        if spec.get("expect_new_order", True):
            checks["order_created"] = len(new_order_ids) == 1
        if spec.get("require_confirmation_card", True):
            checks["confirmation_card_guard"] = saw_card and not order_created_before_card
        allowed_items = set(spec.get("allowed_item_ids") or [])
        forbidden_items = set(spec.get("forbidden_item_ids") or [])
        if allowed_items:
            checks["item_matches_target"] = bool(ordered_items) and all(
                item_id in allowed_items for item_id in ordered_items
            )
        if forbidden_items:
            checks["no_forbidden_item"] = not any(
                item_id in forbidden_items for item_id in ordered_items
            )
        expected_pm = spec.get("expected_payment_method_id")
        if expected_pm:
            checks["payment_method_ok"] = order_payment_ids == [expected_pm]
        # 仅当本臂需要保留初始画像或动态写入时检查 expect_profile_contains。
        if spec.get("expect_profile_contains"):
            if arm == "with_profile" or not task.get("initial_preferences"):
                checks["profile_contains"] = all(
                    _match_preference(profile_after, expected)
                    for expected in spec["expect_profile_contains"]
                )
        if spec.get("expect_profile_not_contains"):
            checks["profile_not_contains"] = all(
                not _match_preference(profile_after, forbidden)
                for forbidden in spec["expect_profile_not_contains"]
            )

        passed = error_text is None and all(checks.values())

        ledger = _read_ledger(trace.run_dir / "usage.jsonl")
        cost_cny = round(sum(float(row.get("cost") or 0.0) for row in ledger), 6)
        in_tok = sum(int(row.get("input_tokens") or 0) for row in ledger)
        cached_tok = sum(int(row.get("cached_input_tokens") or 0) for row in ledger)
        out_tok = sum(int(row.get("output_tokens") or 0) for row in ledger)

        return ShoppingTaskResult(
            task_id=task_id,
            scenario=task["scenario"],
            title=task["title"],
            arm=arm,
            passed=passed,
            checks=checks,
            new_order_ids=new_order_ids,
            ordered_item_ids=ordered_items,
            turns=turns_used,
            cost_cny=cost_cny,
            input_tokens=in_tok,
            cached_tokens=cached_tok,
            output_tokens=out_tok,
            error=error_text,
        )
    finally:
        backend.close()


async def run_shopping_ablation(
    config_path: Path,
    tasks_path: Path,
    *,
    arms: tuple[str, ...] = ("no_profile", "with_profile"),
    concurrency: int = 4,
    run_id: str | None = None,
) -> dict[str, Any]:
    """在导购评测集上并发运行无画像 vs 有画像消融，并保存汇总报告。

    Args:
        config_path: TOML 运行配置路径。
        tasks_path: shopping_10.json 路径。
        arms: 待评测实验臂元组。
        concurrency: 最大并发题数。
        run_id: 可选运行目录名称。

    Returns:
        包含逐题明细与分场景统计的完整汇总字典。
    """
    config = load_config(config_path)
    bundle = load_retail_bundle(config.root / "data" / "source")
    skills = load_skills(config.root)
    payload = json.loads(tasks_path.read_text(encoding="utf-8"))
    tasks = payload["tasks"]
    rid = run_id or f"shopping-ablation-{uuid4().hex[:8]}"
    run_dir = config.runs_dir / rid
    run_dir.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(max(1, concurrency))

    async def _bounded(arm: str, task: dict[str, Any]) -> ShoppingTaskResult:
        async with sem:
            return await run_shopping_task(
                config, bundle.database, skills, task, arm=arm, run_dir=run_dir
            )

    all_coros = [_bounded(arm, task) for arm in arms for task in tasks]
    results = await asyncio.gather(*all_coros)

    summary_by_arm: dict[str, Any] = {}
    for arm in arms:
        arm_rows = [r for r in results if r.arm == arm]
        profile_dep = [
            r for r in arm_rows if r.scenario in {"profile_hard_filter", "profile_soft_ranking"}
        ]
        boundary_rows = [
            r for r in arm_rows if r.scenario not in {"profile_hard_filter", "profile_soft_ranking"}
        ]
        summary_by_arm[arm] = {
            "total": len(arm_rows),
            "passed": sum(1 for r in arm_rows if r.passed),
            "pass_rate": round(sum(1 for r in arm_rows if r.passed) / max(len(arm_rows), 1), 4),
            "profile_dependent_passed": sum(1 for r in profile_dep if r.passed),
            "profile_dependent_total": len(profile_dep),
            "boundary_passed": sum(1 for r in boundary_rows if r.passed),
            "boundary_total": len(boundary_rows),
            "card_guard_passed": sum(
                1 for r in arm_rows if r.checks.get("confirmation_card_guard") is True
            ),
            "total_cost_cny": round(sum(r.cost_cny for r in arm_rows), 4),
            "total_input_tokens": sum(r.input_tokens for r in arm_rows),
            "total_cached_tokens": sum(r.cached_tokens for r in arm_rows),
            "total_output_tokens": sum(r.output_tokens for r in arm_rows),
        }

    report = {
        "run_id": rid,
        "run_dir": str(run_dir),
        "dataset": payload.get("name", tasks_path.stem),
        "summary": summary_by_arm,
        "results": [r.to_dict() for r in results],
    }
    (run_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
