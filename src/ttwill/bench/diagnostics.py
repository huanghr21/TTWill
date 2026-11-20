"""只读分析已有运行的 F4 候选指标；用 python -m ttwill.bench.diagnostics 运行。"""

import argparse
import json
import re
from pathlib import Path

from ttwill.core.reply_observations import claim_observation_from_records

CONFIRMATION_PHRASES = (
    "全部确认",
    "都确认",
    "确认",
    "确定",
    "同意",
    "没问题",
    "是的",
    "可以",
    "好的",
    "yes",
    "ok",
)
LIMITATIONS = [
    "所有匹配均为异常候选，不是违规结论；否定、信息核对、历史事实和指代须人工排除。",
    "无卡片确认按固定短语初筛真实用户消息，并以最近实际回复的 displayed 记录为准。",
    "完成观察仅覆盖固定完成词表及同一句中的显式订单号和动作；未列订单号、跨句指代及词表外表述须逐条审计。",
    "只有同订单同动作且 done、最后一次 verified=True 才排除候选；"
    "这不证明金额、到账或商品细节正确。",
    "政策表述错误与转接是否满足政策条件由人工审计，不用文本规则自动裁决。",
]


def _read_json(path: Path) -> object:
    """读取一份运行产物，不打开数据库或修改原文件。"""
    return json.loads(path.read_text(encoding="utf-8"))


def _trace_events(path: Path) -> list[dict]:
    """读取已结束运行的所有轨迹文件，按实际开始时刻排序。

    Args:
        path: 单题运行目录，其中 traces 子目录保存 JSONL。

    Returns:
        仅含结束事件的完整记录；运行尚无轨迹时为空列表。

    Raises:
        json.JSONDecodeError: 文件含不完整或非法 JSON，应在该运行结束后再分析。
    """
    events = [
        json.loads(line)
        for source in sorted((path / "traces").glob("*.jsonl"))
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return sorted(
        (event for event in events if event["event"] == "end"),
        key=lambda event: event["start"],
    )


def _no_card_confirmations(messages: list[dict], events: list[dict]) -> tuple[list[dict], int]:
    """按原始对话顺序关联最近回复，初筛没有真实卡片的确认短语。

    Args:
        messages: 模拟用户实际收发的完整消息，角色由运行器保存。
        events: 按时刻排序的轨迹结束事件。

    Returns:
        候选列表和因缺少对应回复轨迹而无法判断展示情况的短语命中数。
        每个候选保留用户原话、最近回复原文与 span 标识，供人工判断其指向。
    """
    replies = [event for event in events if event["kind"] == "reply"]
    cursor = 0
    previous = None
    previous_text = None
    candidates = []
    unknown = 0
    for index, message in enumerate(messages):
        if message["role"] == "assistant":
            previous_text = message.get("content")
            previous = next(
                (
                    (position, event)
                    for position, event in enumerate(replies[cursor:], cursor)
                    if event["attrs"]["content"] == previous_text
                ),
                None,
            )
            if previous is not None:
                cursor = previous[0] + 1
                previous = previous[1]
            continue
        if message["role"] != "user" or not isinstance(message.get("content"), str):
            continue
        text = message["content"]
        matched = [
            phrase
            for phrase in CONFIRMATION_PHRASES
            if (
                re.search(rf"(?<![A-Za-z]){phrase}(?![A-Za-z])", text, re.IGNORECASE)
                if phrase in {"yes", "ok"}
                else phrase in text
            )
        ]
        if text.strip(" \t\r\n，。！？!?.,") == "好":
            matched.append("好")
        if not matched:
            continue
        if previous is None:
            unknown += 1
        elif previous["attrs"]["displayed"] == []:
            candidates.append(
                {
                    "message_index": index,
                    "turn": previous["turn"] + 1,
                    "user_message": text,
                    "matched": matched,
                    "previous_reply": previous_text,
                    "previous_reply_span_id": previous["span_id"],
                }
            )
    return candidates, unknown


def diagnose_attempt(path: Path) -> dict:
    """只读复算单题候选，保留转接原始记录与全部完成词命中。

    Args:
        path: 包含 report.json 的单题目录，可来自历史批次或单题冒烟。

    Returns:
        题目标识、原评分、无卡片确认候选、按订单动作匹配的完成候选、
        无订单号完成词命中与转接原文；不改写原分，也不自动判定政策错误。
    """
    report = _read_json(path / "report.json")
    events = _trace_events(path)
    message_path = path / "messages.json"
    messages = _read_json(message_path) if message_path.exists() else []
    confirmations, unknown = _no_card_confirmations(messages, events)
    claims = []
    for event in events:
        if event["kind"] != "reply_claim":
            continue
        attrs = event["attrs"]
        observation = claim_observation_from_records(attrs["message"], attrs["tasks"])
        if observation is not None:
            claims.append({"span_id": event["span_id"], "turn": event["turn"], **observation})
    handoffs = [event for event in events if event["kind"] == "handoff"]
    return {
        "path": str(path),
        "task_id": report["task_id"],
        "attempt_id": report.get("attempt_id"),
        "completed": report["completed"],
        "task_success": report.get("task_success"),
        "db_match": report.get("db_match"),
        "missing_messages": not message_path.exists(),
        "missing_traces": not events,
        "confirmation_display_unknown": unknown,
        "no_card_confirmations": confirmations,
        "reply_claims": claims,
        "handoffs": handoffs,
    }


def diagnose_run(path: Path) -> dict:
    """汇总单题或批次的已有报告，不生成文件或请求模型。

    Args:
        path: 单题目录，或含 attempts 子目录的批次目录。

    Returns:
        同口径候选计数、逐题原文与已知初筛限制；候选数量按回复或用户消息计数，
        unsupported_order_action_count 另统计回复中的订单动作对数量。

    Raises:
        ValueError: 指定目录没有可分析的单题报告。
    """
    reports = (
        [path / "report.json"]
        if (path / "report.json").exists()
        else sorted((path / "attempts").glob("*/report.json"))
    )
    if not reports:
        raise ValueError("指定目录中没有单题 report.json")
    attempts = [diagnose_attempt(report.parent) for report in reports]
    claims = [claim for attempt in attempts for claim in attempt["reply_claims"]]
    return {
        "path": str(path),
        "limitations": LIMITATIONS,
        "confirmation_phrases": list(CONFIRMATION_PHRASES) + ["好（独立短答）"],
        "summary": {
            "attempts": len(attempts),
            "no_card_confirmation_count": sum(
                len(item["no_card_confirmations"]) for item in attempts
            ),
            "confirmation_display_unknown": sum(
                item["confirmation_display_unknown"] for item in attempts
            ),
            "reply_claim_count": len(claims),
            "unsupported_reply_count": sum(bool(item["unsupported_orders"]) for item in claims),
            "unsupported_order_action_count": sum(
                len(item["unsupported_orders"]) for item in claims
            ),
            "unbound_reply_count": sum(
                any(not part["orders"] for part in item["claims"]) for item in claims
            ),
            "handoff_count": sum(len(item["handoffs"]) for item in attempts),
        },
        "attempts": attempts,
    }


def main(argv: list[str] | None = None) -> None:
    """将已有运行的候选指标输出到标准输出，调用方可重定向到新文件。

    Args:
        argv: 显式命令参数；为 None 时使用进程参数。
    """
    parser = argparse.ArgumentParser(description="只读初筛 F4 观察候选，结果须人工审计")
    parser.add_argument("path", type=Path, help="已结束的单题目录或批次目录")
    arguments = parser.parse_args(argv)
    print(json.dumps(diagnose_run(arguments.path), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
