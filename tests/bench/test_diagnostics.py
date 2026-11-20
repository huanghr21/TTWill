"""用离线运行产物验证 F4 候选统计口径和只读分析行为。"""

import json
from pathlib import Path

import pytest

from ttwill.bench.diagnostics import diagnose_run, main


def save_json(path: Path, data: object) -> None:
    """为测试写入一份 JSON 运行产物。"""
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def trace_event(kind: str, attrs: dict, turn: int) -> dict:
    """构造带有时机和关联信息的轨迹结束事件。"""
    return {
        "event": "end",
        "kind": kind,
        "span_id": f"{kind}-{turn}",
        "turn": turn,
        "start": f"2026-11-20T01:00:{turn:02d}+00:00",
        "attrs": attrs,
    }


def attempt(path: Path, *, displayed=None, tasks=None) -> None:
    """创建一份含两轮原始消息、旧完成观察和转人工事件的离线运行。

    Args:
        path: 新测试运行目录。
        displayed: 第一轮实际展示卡片；None 表示没有卡片。
        tasks: 完成观察保存的代码任务摘要；None 表示没有写任务。
    """
    path.mkdir(parents=True)
    save_json(
        path / "report.json",
        {"task_id": "28_zh_identity", "completed": True, "task_success": False, "db_match": False},
    )
    body = "#W5565470 的退货申请已提交。"
    save_json(
        path / "messages.json",
        [
            {"role": "assistant", "content": "您好"},
            {"role": "user", "content": "我想退货"},
            {"role": "assistant", "content": "请核对"},
            {"role": "user", "content": "确认，就这两件"},
            {"role": "assistant", "content": body},
            {"role": "user", "content": "请转人工"},
        ],
    )
    traces = path / "traces"
    traces.mkdir()
    events = [
        trace_event("reply", {"content": "请核对", "displayed": displayed or []}, 1),
        trace_event(
            "reply_claim", {"message": body, "matched": ["已提交"], "tasks": tasks or []}, 2
        ),
        trace_event("reply", {"content": body, "displayed": []}, 2),
        trace_event(
            "handoff",
            {"summary": "用户要求人工核对", "message": "交由人工处理", "user_message": "请转人工"},
            3,
        ),
    ]
    (traces / "chat.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in events), encoding="utf-8"
    )


def test_old_run_is_recomputed_without_modification_and_raw_handoff_is_preserved(tmp_path):
    """旧 reply_claim 缺少新字段时复算候选，保留原始报告、轨迹和转接理由。"""
    path = tmp_path / "single"
    attempt(path)
    before = {source: source.read_bytes() for source in path.rglob("*") if source.is_file()}
    result = diagnose_run(path)
    assert result["summary"]["no_card_confirmation_count"] == 1
    assert result["summary"]["unsupported_reply_count"] == 1
    assert result["summary"]["unsupported_order_action_count"] == 1
    assert result["summary"]["handoff_count"] == 1
    item = result["attempts"][0]
    assert item["no_card_confirmations"][0]["previous_reply"] == "请核对"
    assert item["no_card_confirmations"][0]["user_message"] == "确认，就这两件"
    assert item["handoffs"][0]["attrs"]["user_message"] == "请转人工"
    assert item["task_success"] is False
    assert all(source.read_bytes() == content for source, content in before.items())
    assert set(before) == {source for source in path.rglob("*") if source.is_file()}


def test_batch_counts_by_reply_and_uses_actual_display_instead_of_fake_text(tmp_path):
    """真实卡片消除无卡片候选，正文自称卡片不会代替实际 displayed 记录。"""
    root = tmp_path / "batch"
    attempt(root / "attempts" / "001", displayed=[{"operation_id": "actual-op"}])
    attempt(
        root / "attempts" / "002",
        tasks=[
            {
                "task_id": "address",
                "action": "modify_pending_order_address",
                "order_id": "#W5565470",
                "status": "done",
                "verification": {"verified": True},
            }
        ],
    )
    result = diagnose_run(root)
    assert result["summary"]["attempts"] == 2
    assert result["summary"]["no_card_confirmation_count"] == 1
    assert result["summary"]["unsupported_reply_count"] == 2
    assert result["summary"]["handoff_count"] == 2


def test_missing_messages_and_traces_are_reported_instead_of_assumed_clean(tmp_path):
    """产物缺失时明确标记，不把无法测量当作没有异常。"""
    path = tmp_path / "single"
    attempt(path)
    (path / "messages.json").unlink()
    (path / "traces" / "chat.jsonl").unlink()
    item = diagnose_run(path)["attempts"][0]
    assert item["missing_messages"] is True and item["missing_traces"] is True


def test_english_short_phrase_does_not_match_simulator_markup(tmp_path):
    """英文确认短语按单词边界匹配，不把模拟器 invoke 标记里的 ok 当确认。"""
    path = tmp_path / "single"
    attempt(path)
    messages = json.loads((path / "messages.json").read_text())
    messages[3]["content"] = '<invoke name="assistant">我想改商品</invoke>'
    save_json(path / "messages.json", messages)
    assert diagnose_run(path)["summary"]["no_card_confirmation_count"] == 0


def test_cli_prints_json_and_no_report_fails_explicitly(tmp_path, capsys):
    """命令只输出 JSON，输入没有报告时明确失败。"""
    path = tmp_path / "single"
    attempt(path)
    main([str(path)])
    assert json.loads(capsys.readouterr().out)["summary"]["unsupported_reply_count"] == 1
    with pytest.raises(ValueError, match="report.json"):
        diagnose_run(tmp_path / "missing")
