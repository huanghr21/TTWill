"""按静态单价离线汇总单题或批次的 token 消耗与费用，区分 Agent 侧与评测开销。"""

import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from ttwill.config import AppConfig, ModelConfig, load_config
from ttwill.llm.types import Usage

ROLES = ("agent", "user_simulator", "evaluator")


@dataclass
class _RoleTotals:
    """累计单个角色（Agent / 模拟用户 / 判分器）的调用次数、token 与费用。"""

    calls: int = 0
    ok_calls: int = 0
    error_calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost: Decimal = field(default_factory=lambda: Decimal(0))
    missing_price_calls: int = 0
    missing_usage_calls: int = 0

    def add(
        self,
        *,
        ok: bool,
        usage: Usage | None,
        cost_value: float | None,
        latency_ms: float | None,
    ) -> None:
        """累加一条 usage.jsonl 记录。"""
        self.calls += 1
        if ok:
            self.ok_calls += 1
        else:
            self.error_calls += 1
        if latency_ms is not None:
            self.latency_ms += float(latency_ms)
        if usage is None:
            self.missing_usage_calls += 1
            return
        self.input_tokens += usage.input_tokens
        self.cached_input_tokens += usage.cached_input_tokens
        self.output_tokens += usage.output_tokens
        if cost_value is None:
            self.missing_price_calls += 1
        else:
            self.cost += Decimal(str(cost_value))

    def merge(self, other: "_RoleTotals") -> None:
        """合并另一份同角色统计。"""
        self.calls += other.calls
        self.ok_calls += other.ok_calls
        self.error_calls += other.error_calls
        self.input_tokens += other.input_tokens
        self.cached_input_tokens += other.cached_input_tokens
        self.output_tokens += other.output_tokens
        self.latency_ms += other.latency_ms
        self.cost += other.cost
        self.missing_price_calls += other.missing_price_calls
        self.missing_usage_calls += other.missing_usage_calls

    def to_dict(
        self,
        *,
        currency: str,
        task_count: int = 0,
        user_turns: int = 0,
    ) -> dict[str, Any]:
        """转为 JSON 友好的汇总字典，包含总量、题均和轮均指标。"""
        non_cached = self.input_tokens - self.cached_input_tokens
        total_tokens = self.input_tokens + self.output_tokens
        cost_known = self.missing_price_calls == 0
        total_cost = round(float(self.cost), 6) if cost_known else None
        result: dict[str, Any] = {
            "calls": self.calls,
            "ok_calls": self.ok_calls,
            "error_calls": self.error_calls,
            "input_tokens": self.input_tokens,
            "non_cached_input_tokens": non_cached,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": total_tokens,
            "cache_hit_rate": round(self.cached_input_tokens / self.input_tokens, 4)
            if self.input_tokens
            else 0.0,
            "cost": total_cost,
            "currency": currency,
            "latency_ms": round(self.latency_ms, 1),
            "missing_price_calls": self.missing_price_calls,
            "missing_usage_calls": self.missing_usage_calls,
        }
        if task_count > 0:
            result["per_task"] = {
                "calls": round(self.calls / task_count, 2),
                "input_tokens": round(self.input_tokens / task_count, 1),
                "output_tokens": round(self.output_tokens / task_count, 1),
                "total_tokens": round(total_tokens / task_count, 1),
                "cost": round(float(self.cost / task_count), 6) if cost_known else None,
            }
        if user_turns > 0:
            result["per_turn"] = {
                "calls": round(self.calls / user_turns, 2),
                "input_tokens": round(self.input_tokens / user_turns, 1),
                "output_tokens": round(self.output_tokens / user_turns, 1),
                "total_tokens": round(total_tokens / user_turns, 1),
                "cost": round(float(self.cost / user_turns), 6) if cost_known else None,
            }
        return result


def _pricing_currency(config: AppConfig) -> str:
    """确认所有已配置单价的模型档位使用同一币种。"""
    currencies = {
        model.currency
        for model in config.models.values()
        if model.input_cost_per_million is not None or model.output_cost_per_million is not None
    }
    if not currencies:
        return "CNY"
    if len(currencies) > 1:
        raise ValueError(f"模型单价币种不一致：{sorted(currencies)}")
    return next(iter(currencies))


def _resolve_model_config(record: dict[str, Any], config: AppConfig) -> ModelConfig | None:
    """按档位名或模型名匹配配置中的单价定义。"""
    tier = record.get("tier")
    if isinstance(tier, str) and tier in config.models:
        return config.models[tier]
    for field_name in ("requested_model", "model"):
        model_name = record.get(field_name)
        if not isinstance(model_name, str):
            continue
        for candidate in config.models.values():
            if candidate.model == model_name:
                return candidate
        # 兼容服务返回带版本后缀的模型名（如 deepseek-flash -> deepseek-v4.1-flash）。
        lowered = model_name.lower()
        for candidate in config.models.values():
            if candidate.model.lower() in lowered:
                return candidate
    return None


def _record_role(record: dict[str, Any]) -> str:
    """区分 Agent 侧、模拟用户与判分器三类调用。"""
    role = record.get("role")
    if role in {"user_simulator", "evaluator"}:
        return role
    return "agent"


def _parse_ledger_usage(record: dict[str, Any]) -> Usage | None:
    """从 usage.jsonl 记录中还原合法 Usage 对象。"""
    input_tokens = record.get("input_tokens")
    output_tokens = record.get("output_tokens")
    cached_tokens = record.get("cached_input_tokens")
    if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
        return None
    cached = cached_tokens if isinstance(cached_tokens, int) else 0
    if input_tokens < 0 or output_tokens < 0 or cached < 0 or cached > input_tokens:
        return None
    return Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached,
    )


def _count_user_turns(attempt_dir: Path) -> int:
    """统计单题对话中的真实用户轮次。"""
    messages_path = attempt_dir / "messages.json"
    if not messages_path.exists():
        return 0
    messages = json.loads(messages_path.read_text(encoding="utf-8"))
    if not isinstance(messages, list):
        return 0
    return sum(1 for item in messages if isinstance(item, dict) and item.get("role") == "user")


def summarize_attempt_costs(attempt_dir: Path, config: AppConfig) -> dict[str, Any]:
    """只读重算单题尝试目录的 token 消耗与费用。

    主指标以 Agent 侧（`agent`）为准；模拟用户（`user_simulator`）和判分器
    （`evaluator`）单独列示，不混入 Agent 架构成本比较。

    Args:
        attempt_dir: 单个评测尝试目录（含 `usage.jsonl` 与可选 `messages.json`、`report.json`）。
        config: 提供静态单价与币种的运行配置。

    Returns:
        包含单题标识、用户轮数、按角色拆分与合计的 token 及费用汇总。
    """
    currency = _pricing_currency(config)
    by_role = {role: _RoleTotals() for role in ROLES}
    total = _RoleTotals()
    ledger = attempt_dir / "usage.jsonl"
    if ledger.exists():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            role = _record_role(record)
            usage = _parse_ledger_usage(record)
            model_cfg = _resolve_model_config(record, config)
            cost_value = usage.cost(model_cfg) if usage is not None and model_cfg else None
            ok = record.get("status") != "error"
            latency_ms = record.get("latency_ms")
            by_role[role].add(ok=ok, usage=usage, cost_value=cost_value, latency_ms=latency_ms)
            total.add(ok=ok, usage=usage, cost_value=cost_value, latency_ms=latency_ms)

    report_path = attempt_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    metadata_path = attempt_dir / "metadata.json"
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    )
    user_turns = _count_user_turns(attempt_dir)
    return {
        "task_id": report.get("task_id") or metadata.get("task_id") or attempt_dir.name,
        "group": metadata.get("group", "D"),
        "completed": bool(report.get("completed", False)),
        "task_success": report.get("task_success"),
        "db_match": report.get("db_match"),
        "user_turns": user_turns,
        "currency": currency,
        "agent": by_role["agent"].to_dict(currency=currency, user_turns=user_turns),
        "user_simulator": by_role["user_simulator"].to_dict(
            currency=currency, user_turns=user_turns
        ),
        "evaluator": by_role["evaluator"].to_dict(currency=currency, user_turns=user_turns),
        "total": total.to_dict(currency=currency, user_turns=user_turns),
    }


def _dataset_task_ids(config: AppConfig, dataset: str) -> set[str]:
    """读取指定固定任务集的题号集合，用于从全量批次筛出子集（如 retail_50）。"""
    from ttwill.bench.tasks import load_task_bundle

    bundle = load_task_bundle(
        config.root / "data" / "source", config.root / "data" / "tasks", dataset
    )
    return {task["id"] for task in bundle.tasks}


def summarize_batch_costs(
    config_path: Path,
    batch_dir: Path,
    *,
    dataset_filter: str | None = None,
) -> dict[str, Any]:
    """按配置单价只读重算整个批次目录的 token 消耗与费用。

    既可用于新跑批次，也可用于历史批次（如 `retail-114-006/007/008-complete`）的离线重算，
    不修改批次目录中的任何已有文件。

    Args:
        config_path: 含各模型静态单价的配置文件路径。
        batch_dir: 批次目录（含 `summary.json` 与 `attempts/*`）。
        dataset_filter: 可选子集名称（如 `retail_50`、`dev_64`、`dev_quick`），
            用于在全量批次中仅统计对应子集的费用。

    Returns:
        按组、按角色（Agent 主指标 + 模拟用户/判分器/合计）、按题与按轮的完整成本报告。

    Raises:
        FileNotFoundError: 批次目录或 `summary.json` 不存在。
        ValueError: 单价币种不一致或筛选数据集名无效。
    """
    config = load_config(config_path)
    currency = _pricing_currency(config)
    batch_dir = batch_dir.resolve()
    summary_path = batch_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    allowed_ids = _dataset_task_ids(config, dataset_filter) if dataset_filter else None

    role_totals = {role: _RoleTotals() for role in ROLES}
    grand_total = _RoleTotals()
    tasks: list[dict[str, Any]] = []
    total_user_turns = 0
    completed_tasks = 0

    for item in summary.get("results", []):
        task_id = item.get("task_id")
        if allowed_ids is not None and task_id not in allowed_ids:
            continue
        attempt_dir = batch_dir / item["output"]
        if not attempt_dir.exists():
            continue
        attempt_summary = summarize_attempt_costs(attempt_dir, config)
        tasks.append(attempt_summary)
        total_user_turns += attempt_summary["user_turns"]
        if attempt_summary["completed"]:
            completed_tasks += 1
        # 重新累加原始高精度计数，避免中间舍入误差。
        ledger = attempt_dir / "usage.jsonl"
        if ledger.exists():
            for line in ledger.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                role = _record_role(record)
                usage = _parse_ledger_usage(record)
                model_cfg = _resolve_model_config(record, config)
                cost_value = usage.cost(model_cfg) if usage is not None and model_cfg else None
                ok = record.get("status") != "error"
                latency_ms = record.get("latency_ms")
                role_totals[role].add(
                    ok=ok, usage=usage, cost_value=cost_value, latency_ms=latency_ms
                )
                grand_total.add(ok=ok, usage=usage, cost_value=cost_value, latency_ms=latency_ms)

    task_count = len(tasks)
    pricing = {
        tier: {
            "model": model.model,
            "currency": model.currency,
            "input_cost_per_million": model.input_cost_per_million,
            "cached_input_cost_per_million": model.cached_input_cost_per_million,
            "output_cost_per_million": model.output_cost_per_million,
        }
        for tier, model in config.models.items()
    }
    return {
        "batch_dir": str(batch_dir),
        "group": summary.get("group", "D"),
        "dataset": summary.get("dataset"),
        "dataset_filter": dataset_filter,
        "seed": summary.get("seed"),
        "currency": currency,
        "pricing": pricing,
        "task_count": task_count,
        "completed_tasks": completed_tasks,
        "total_user_turns": total_user_turns,
        "avg_user_turns": round(total_user_turns / task_count, 2) if task_count else 0.0,
        "agent": role_totals["agent"].to_dict(
            currency=currency, task_count=task_count, user_turns=total_user_turns
        ),
        "user_simulator": role_totals["user_simulator"].to_dict(
            currency=currency, task_count=task_count, user_turns=total_user_turns
        ),
        "evaluator": role_totals["evaluator"].to_dict(
            currency=currency, task_count=task_count, user_turns=total_user_turns
        ),
        "total": grand_total.to_dict(
            currency=currency, task_count=task_count, user_turns=total_user_turns
        ),
        "tasks": tasks,
    }
