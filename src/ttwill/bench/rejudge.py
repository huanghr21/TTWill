"""F11 #16 离线 NL 断言升级重判与轻量复核清单生成，不覆盖官方原分。"""

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tau2.data_model.message import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.simulation import TerminationReason
from tau2.data_model.tasks import Task

from ttwill.bench.evaluation import INCOMPLETE_REASONS, evaluate_task
from ttwill.bench.runner import _model_args
from ttwill.config import ConfigError, load_config
from ttwill.core.reply_guards import detect_role_tags

KNOWN_UPSTREAM_BUG_IDS = frozenset({"20", "37", "100"})
_CONFIRM_CUE_PATTERN = re.compile(r"确认|同意|好的|可以|没问题|提交|请办理|全部确认")
_STOP_TOKEN = "###STOP###"


def _load_messages(path: Path) -> list[Message]:
    """将已保存的 messages.json 还原为官方 τ² Message 列表。"""
    raw_items = json.loads(path.read_text(encoding="utf-8"))
    mapping = {
        "user": UserMessage,
        "assistant": AssistantMessage,
        "system": SystemMessage,
        "tool": ToolMessage,
    }
    messages: list[Message] = []
    for item in raw_items:
        cls = mapping.get(item.get("role"))
        if cls is None:
            continue
        messages.append(cls.model_validate(item))
    return messages


def _canonical_id(task_id: str) -> str:
    """从 *_zh_identity 还原原题编号。"""
    return task_id.removesuffix("_zh_identity")


def _trace_has_span(attempt_dir: Path, span_name: str) -> list[dict[str, Any]]:
    """检查单题轨迹目录中是否包含指定名称的 span，并返回其 attrs 列表。"""
    traces_dir = attempt_dir / "traces"
    if not traces_dir.exists():
        return []
    hits: list[dict[str, Any]] = []
    for trace_file in sorted(traces_dir.glob("*.jsonl")):
        for line in trace_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("kind") == span_name or record.get("name") == span_name:
                hits.append(record.get("attrs") or {})
    return hits


def _has_confirm_and_stop(messages: list[dict[str, Any]]) -> bool:
    """检查是否存在同一条用户消息同时包含确认语义与 ###STOP### 结束符。"""
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = str(msg.get("content") or "")
        if _STOP_TOKEN in content and _CONFIRM_CUE_PATTERN.search(content):
            return True
    return False


def _has_role_tag_user_message(messages: list[dict[str, Any]]) -> list[str]:
    """检测用户消息中出现的角色标签命中项。"""
    tags: list[str] = []
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = str(msg.get("content") or "")
        tags.extend(detect_role_tags(content))
    return tags


def rejudge_nl_failures(
    config_path: Path,
    batch_dir: Path,
    *,
    tiers: tuple[str, ...] = ("pro", "flash_thinking"),
    evaluator=evaluate_task,
) -> dict[str, Any]:
    """基于已保存对话对批次中 NL 失败项离线升级重判，不覆盖官方原分。

    Args:
        config_path: 模型档位配置文件路径，须包含 tiers 中列出的全部档位。
        batch_dir: 已完成的批量评测目录，须包含 summary.json。
        tiers: 按顺序尝试的升级判分档位，默认先 pro 后 flash_thinking。
        evaluator: 判分函数，默认使用 bench.evaluation.evaluate_task，测试可注入假实现。

    Returns:
        包含官方原分、升级重判后分数（另列一栏）及逐题重判明细的报告，同时写入
        batch_dir / "nl_rejudge.json"。

    Raises:
        ConfigError: 配置缺少 tiers 中的某个模型档位。
        FileNotFoundError: 批次目录缺少 summary.json。
    """
    config = load_config(config_path)
    missing = set(tiers) - config.models.keys()
    if missing:
        raise ConfigError(f"离线重判缺少模型档位：{', '.join(sorted(missing))}")
    tier_args = {
        tier: (f"openai/{config.models[tier].model}", _model_args(config, config.models[tier]))
        for tier in tiers
    }
    summary = json.loads((batch_dir / "summary.json").read_text(encoding="utf-8"))
    results = summary["results"]
    completed_results = [item for item in results if item.get("completed")]

    rejudged_tasks: list[dict[str, Any]] = []
    upgraded_success_count = 0

    for item in completed_results:
        attempt_dir = batch_dir / item["output"]
        report = json.loads((attempt_dir / "report.json").read_text(encoding="utf-8"))
        reward_info = report.get("reward_info") or {}
        nl_checks = reward_info.get("nl_assertions") or []
        failed_assertions = [
            check["nl_assertion"] for check in nl_checks if not check.get("met", False)
        ]
        if not failed_assertions:
            if report.get("task_success"):
                upgraded_success_count += 1
            continue

        task = Task.model_validate(
            json.loads((attempt_dir / "task.json").read_text(encoding="utf-8"))
        )
        initial_db = json.loads((attempt_dir / "initial_database.json").read_text(encoding="utf-8"))
        final_db = json.loads((attempt_dir / "final_database.json").read_text(encoding="utf-8"))
        messages = _load_messages(attempt_dir / "messages.json")
        termination = TerminationReason(report["termination_reason"])

        remaining = list(failed_assertions)
        tier_history: list[dict[str, Any]] = []
        for tier in tiers:
            if not remaining:
                break
            nl_model, nl_model_args = tier_args[tier]
            subset_criteria = task.evaluation_criteria.model_copy(
                update={"nl_assertions": remaining}
            )
            subset_task = task.model_copy(update={"evaluation_criteria": subset_criteria})
            re_eval = evaluator(
                subset_task,
                initial_db,
                final_db,
                messages,
                termination_reason=termination,
                nl_model=nl_model,
                nl_model_args=nl_model_args,
            )
            checks = (re_eval.get("reward_info") or {}).get("nl_assertions") or []
            tier_history.append({"tier": tier, "model": nl_model, "checks": checks})
            passed_set = {c["nl_assertion"] for c in checks if c.get("met")}
            remaining = [assertion for assertion in remaining if assertion not in passed_set]

        env_checks = reward_info.get("env_assertions") or []
        env_ok = all(check.get("met", False) for check in env_checks)
        normal_end = termination not in INCOMPLETE_REASONS
        upgraded_nl_ok = len(remaining) == 0
        upgraded_success = bool(report.get("db_match") and env_ok and normal_end and upgraded_nl_ok)
        if upgraded_success:
            upgraded_success_count += 1
        rejudged_tasks.append(
            {
                "task_id": item["task_id"],
                "output": item["output"],
                "db_match": bool(report.get("db_match")),
                "official_task_success": bool(report.get("task_success")),
                "failed_nl_before": failed_assertions,
                "failed_nl_after": remaining,
                "upgraded_nl_passed": upgraded_nl_ok,
                "upgraded_task_success": upgraded_success,
                "tiers": tier_history,
            }
        )

    completed_count = len(completed_results)
    official_success_count = sum(1 for item in completed_results if item.get("task_success"))
    output_report = {
        "batch_id": summary.get("batch_id"),
        "dataset": summary.get("dataset"),
        "tiers": list(tiers),
        "generated_at": datetime.now(UTC).isoformat(),
        "completed": completed_count,
        "official_task_success_count": official_success_count,
        "official_task_success_rate": (
            official_success_count / completed_count if completed_count else None
        ),
        "upgraded_task_success_count": upgraded_success_count,
        "upgraded_task_success_rate": (
            upgraded_success_count / completed_count if completed_count else None
        ),
        "rejudged_count": len(rejudged_tasks),
        "flipped_to_pass_count": sum(
            1
            for row in rejudged_tasks
            if not row["official_task_success"] and row["upgraded_task_success"]
        ),
        "rejudged_tasks": rejudged_tasks,
    }
    (batch_dir / "nl_rejudge.json").write_text(
        json.dumps(output_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return output_report


def build_review_checklist(
    batch_dir: Path,
    *,
    rejudge_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """为已完成批次自动生成 #16 轻量复核清单（JSON 与 Markdown）。

    覆盖五类需关注样本：
    1. db_match=True 但 NL 失败的题；
    2. 用户消息中确认与 ###STOP### 同条的题；
    3. 带角色标签的题；
    4. 已知上游参考缺陷题（20、37、100）；
    5. #14 第二次仍金额冲突而放行的题。

    Args:
        batch_dir: 已完成的批量评测目录。
        rejudge_report: 可选的离线重判报告；为 None 时自动尝试读取 nl_rejudge.json。

    Returns:
        复核清单字典，同时写入 review_checklist.json 与 review_checklist.md。
    """
    summary = json.loads((batch_dir / "summary.json").read_text(encoding="utf-8"))
    if rejudge_report is None and (batch_dir / "nl_rejudge.json").exists():
        rejudge_report = json.loads((batch_dir / "nl_rejudge.json").read_text(encoding="utf-8"))
    rejudge_by_id = {
        row["task_id"]: row for row in (rejudge_report or {}).get("rejudged_tasks", [])
    }

    items: list[dict[str, Any]] = []
    for result in summary["results"]:
        if not result.get("completed"):
            continue
        attempt_dir = batch_dir / result["output"]
        report = json.loads((attempt_dir / "report.json").read_text(encoding="utf-8"))
        raw_messages = json.loads((attempt_dir / "messages.json").read_text(encoding="utf-8"))
        nl_checks = (report.get("reward_info") or {}).get("nl_assertions") or []
        failed_nl = [c["nl_assertion"] for c in nl_checks if not c.get("met", False)]
        reasons: list[str] = []
        details: dict[str, Any] = {}

        if report.get("db_match") and failed_nl:
            reasons.append("db_match_nl_fail")
            details["failed_nl"] = failed_nl
        if _has_confirm_and_stop(raw_messages):
            reasons.append("confirm_and_stop_same_message")
        role_tags = _has_role_tag_user_message(raw_messages)
        if role_tags:
            reasons.append("role_tag_input")
            details["role_tags"] = role_tags
        if _canonical_id(result["task_id"]) in KNOWN_UPSTREAM_BUG_IDS:
            reasons.append("known_upstream_bug")
        conflict_allowed = _trace_has_span(attempt_dir, "reply_card_amount_conflict_allowed")
        if conflict_allowed:
            reasons.append("amount_conflict_allowed_second_try")
            details["amount_conflict_allowed"] = conflict_allowed

        if not reasons:
            continue
        rejudge_row = rejudge_by_id.get(result["task_id"])
        items.append(
            {
                "task_id": result["task_id"],
                "output": result["output"],
                "official_task_success": bool(report.get("task_success")),
                "db_match": bool(report.get("db_match")),
                "upgraded_task_success": (
                    rejudge_row["upgraded_task_success"]
                    if rejudge_row is not None
                    else bool(report.get("task_success"))
                ),
                "reasons": reasons,
                "details": details,
                "review_verdict": None,
                "review_note": "",
            }
        )

    checklist = {
        "batch_id": summary.get("batch_id"),
        "dataset": summary.get("dataset"),
        "generated_at": datetime.now(UTC).isoformat(),
        "total_completed": summary.get("completed", 0),
        "official_task_success_count": summary.get("task_success_count", 0),
        "upgraded_task_success_count": (
            rejudge_report["upgraded_task_success_count"]
            if rejudge_report is not None
            else summary.get("task_success_count", 0)
        ),
        "flagged_count": len(items),
        "items": items,
    }
    (batch_dir / "review_checklist.json").write_text(
        json.dumps(checklist, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    official_line = (
        f"- 官方原分（flash 关思考）："
        f"**{checklist['official_task_success_count']}/{checklist['total_completed']}**"
    )
    upgraded_line = (
        f"- 升级重判分（pro → flash_thinking，另列一栏不改原分）："
        f"**{checklist['upgraded_task_success_count']}/{checklist['total_completed']}**"
    )
    md_lines = [
        f"# 轻量复核清单（{checklist['dataset']} / {checklist['batch_id']}）",
        "",
        official_line,
        upgraded_line,
        f"- 待复核题数：**{checklist['flagged_count']}**",
        "",
        "| 题号 | 目录 | 官方成功 | DB 一致 | 升级后成功 | 触发原因 | 复核结论 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in items:
        md_lines.append(
            f"| `{row['task_id']}` | `{row['output']}` | {row['official_task_success']} | "
            f"{row['db_match']} | {row['upgraded_task_success']} | "
            f"{', '.join(row['reasons'])} | 待复核 |"
        )
    (batch_dir / "review_checklist.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return checklist
