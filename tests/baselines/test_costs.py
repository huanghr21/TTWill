"""成本统计与 CNY 空闲时段静态单价离线测试。"""

import json
from pathlib import Path

import pytest

from ttwill.bench.costs import summarize_attempt_costs, summarize_batch_costs
from ttwill.config import ModelConfig, load_config
from ttwill.llm.types import Usage

ROOT = Path(__file__).resolve().parents[2]


def test_config_toml_loads_deepseek_cny_off_peak_rates() -> None:
    """确认根目录 config.toml 三个档位已配置 DeepSeek 空闲时段人民币单价。"""
    config = load_config(ROOT / "config.toml")
    flash = config.models["flash"]
    flash_thinking = config.models["flash_thinking"]
    pro = config.models["pro"]

    assert flash.currency == "CNY"
    assert flash.input_cost_per_million == 1.00
    assert flash.cached_input_cost_per_million == 0.02
    assert flash.output_cost_per_million == 4.00

    assert flash_thinking.currency == "CNY"
    assert flash_thinking.input_cost_per_million == 1.00
    assert flash_thinking.cached_input_cost_per_million == 0.02
    assert flash_thinking.output_cost_per_million == 4.00

    assert pro.currency == "CNY"
    assert pro.input_cost_per_million == 4.50
    assert pro.cached_input_cost_per_million == 0.15
    assert pro.output_cost_per_million == 13.50


def test_usage_cost_separates_cny_from_cost_usd() -> None:
    """CNY 单价通过 cost() 计算且不误填入 cost_usd()，USD 单价保持原行为。"""
    usage = Usage(input_tokens=1_000_000, cached_input_tokens=800_000, output_tokens=100_000)
    cny_model = ModelConfig(
        model="deepseek-flash",
        currency="CNY",
        input_cost_per_million=1.00,
        cached_input_cost_per_million=0.02,
        output_cost_per_million=4.00,
    )
    # 未命中 200k * 1.00 = 0.20；命中 800k * 0.02 = 0.016；输出 100k * 4.00 = 0.40 -> 0.616 CNY
    assert usage.cost(cny_model) == pytest.approx(0.616)
    assert usage.cost_usd(cny_model) is None

    usd_model = ModelConfig(
        model="test-usd",
        currency="USD",
        input_cost_per_million=2.0,
        cached_input_cost_per_million=0.5,
        output_cost_per_million=4.0,
    )
    assert usage.cost_usd(usd_model) == pytest.approx(1.2)


def test_summarize_attempt_and_batch_costs_by_role_and_turn(tmp_path: Path) -> None:
    """离线重算能严格区分 Agent 主指标与模拟用户/判分器，并按题和按轮汇总。"""
    config = load_config(ROOT / "config.toml")
    batch_dir = tmp_path / "batch"
    attempt1 = batch_dir / "attempts" / "001"
    attempt2 = batch_dir / "attempts" / "002"
    attempt1.mkdir(parents=True)
    attempt2.mkdir(parents=True)

    # attempt 1（6_zh_identity，属于 retail_50）：2 轮用户消息，
    # Agent 2 次 flash + 模拟用户 1 次 pro + 判分 1 次 flash
    (attempt1 / "metadata.json").write_text(
        json.dumps({"task_id": "6_zh_identity", "group": "D"}), encoding="utf-8"
    )
    (attempt1 / "report.json").write_text(
        json.dumps(
            {
                "task_id": "6_zh_identity",
                "completed": True,
                "task_success": True,
                "db_match": True,
            }
        ),
        encoding="utf-8",
    )
    (attempt1 / "messages.json").write_text(
        json.dumps(
            [
                {"role": "assistant", "content": "您好"},
                {"role": "user", "content": "我要取消订单"},
                {"role": "assistant", "content": "请确认"},
                {"role": "user", "content": "确认"},
            ]
        ),
        encoding="utf-8",
    )
    (attempt1 / "usage.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "tier": "flash",
                        "requested_model": "deepseek-flash",
                        "model": "deepseek-flash",
                        "input_tokens": 100_000,
                        "cached_input_tokens": 50_000,
                        "output_tokens": 10_000,
                        "cost_usd": None,
                        "latency_ms": 500.0,
                        "status": "ok",
                    }
                ),
                json.dumps(
                    {
                        "role": "user_simulator",
                        "tier": None,
                        "requested_model": "deepseek-v4-pro",
                        "model": "deepseek-v4-pro",
                        "input_tokens": 20_000,
                        "cached_input_tokens": 0,
                        "output_tokens": 5_000,
                        "cost_usd": None,
                        "latency_ms": 1200.0,
                        "status": "ok",
                    }
                ),
                json.dumps(
                    {
                        "role": "evaluator",
                        "tier": None,
                        "requested_model": "deepseek-flash",
                        "model": "deepseek-flash",
                        "input_tokens": 10_000,
                        "cached_input_tokens": 0,
                        "output_tokens": 1_000,
                        "cost_usd": None,
                        "latency_ms": 300.0,
                        "status": "ok",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # attempt 2（0_zh_identity，属于 dev_64，不属于 retail_50）
    (attempt2 / "metadata.json").write_text(
        json.dumps({"task_id": "0_zh_identity", "group": "D"}), encoding="utf-8"
    )
    (attempt2 / "report.json").write_text(
        json.dumps(
            {
                "task_id": "0_zh_identity",
                "completed": True,
                "task_success": False,
                "db_match": False,
            }
        ),
        encoding="utf-8",
    )
    (attempt2 / "messages.json").write_text(
        json.dumps([{"role": "user", "content": "查一下订单"}]), encoding="utf-8"
    )
    (attempt2 / "usage.jsonl").write_text(
        json.dumps(
            {
                "tier": "flash",
                "requested_model": "deepseek-flash",
                "model": "deepseek-flash",
                "input_tokens": 50_000,
                "cached_input_tokens": 0,
                "output_tokens": 5_000,
                "cost_usd": None,
                "latency_ms": 400.0,
                "status": "ok",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    (batch_dir / "summary.json").write_text(
        json.dumps(
            {
                "group": "D",
                "dataset": "retail_114",
                "seed": 0,
                "results": [
                    {"task_id": "6_zh_identity", "output": "attempts/001"},
                    {"task_id": "0_zh_identity", "output": "attempts/002"},
                ],
            }
        ),
        encoding="utf-8",
    )

    single = summarize_attempt_costs(attempt1, config)
    assert single["user_turns"] == 2
    assert single["currency"] == "CNY"
    # Agent: (50k*1.00 + 50k*0.02 + 10k*4.00)/1M = (50 + 1 + 40)/1000 = 0.091 CNY
    assert single["agent"]["cost"] == pytest.approx(0.091)
    assert single["agent"]["per_turn"]["cost"] == pytest.approx(0.0455)
    # User sim (pro): (20k*4.50 + 5k*13.50)/1M = (90 + 67.5)/1000 = 0.1575 CNY
    assert single["user_simulator"]["cost"] == pytest.approx(0.1575)
    # Evaluator (flash): (10k*1.00 + 1k*4.00)/1M = 0.014 CNY
    assert single["evaluator"]["cost"] == pytest.approx(0.014)
    assert single["total"]["cost"] == pytest.approx(0.091 + 0.1575 + 0.014)

    # 全量批次汇总
    full = summarize_batch_costs(ROOT / "config.toml", batch_dir)
    assert full["task_count"] == 2
    assert full["total_user_turns"] == 3
    # attempt2 Agent: (50k*1.00 + 5k*4.00)/1M = 0.070 CNY -> Agent total = 0.161 CNY
    assert full["agent"]["cost"] == pytest.approx(0.161)
    assert full["agent"]["per_task"]["cost"] == pytest.approx(0.0805)

    # 筛选 retail_50 子集时只统计 6_zh_identity
    subset = summarize_batch_costs(ROOT / "config.toml", batch_dir, dataset_filter="retail_50")
    assert subset["task_count"] == 1
    assert subset["agent"]["cost"] == pytest.approx(0.091)
    assert subset["tasks"][0]["task_id"] == "6_zh_identity"
