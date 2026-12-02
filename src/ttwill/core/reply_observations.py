"""初筛正文完成表述，仅生成供人工核对的观察，不参与办理或回复拦截。"""

import re
from collections.abc import Iterable
from copy import deepcopy

from ttwill.core.tasks import Task

COMPLETION_CLAIMS = ("已取消", "已退款", "已退货", "已换货", "已修改", "已提交", "已下单")
ORDER_PATTERN = re.compile(r"(?<![A-Za-z0-9])#?[Ww]\d+(?![A-Za-z0-9])")
ACTION_HINTS = {
    "cancel_pending_order": ("取消",),
    "return_delivered_order_items": ("退货",),
    "exchange_delivered_order_items": ("换货",),
    "create_order": ("下单", "创建订单", "新订单"),
}
MODIFICATION_HINTS = {
    "modify_pending_order_address": ("地址",),
    "modify_pending_order_payment": ("支付方式", "付款方式"),
    "modify_pending_order_items": ("商品",),
}


def reply_claim_observation(message: str, tasks: Iterable[Task]) -> dict | None:
    """提取代码任务事实并生成固定完成词表的观察内容。

    Args:
        message: 模型回复原正文，不包含代码附加的确认卡片。
        tasks: 当前代码维护的任务；只保留写任务及最后一次核验事实。

    Returns:
        保留 message、matched、tasks，并附加分句 claims 和 unsupported_orders
        候选的字典；固定词表未命中时返回 None。候选不代表虚构完成结论。
    """
    records = []
    for task in tasks:
        if not task.is_write:
            continue
        verification = next(
            (fact["verification"] for fact in reversed(task.facts) if "verification" in fact),
            {},
        )
        records.append(
            {
                "task_id": task.id,
                "action": task.action,
                "order_id": task.order_id,
                "status": task.status,
                "verification": {
                    key: deepcopy(verification[key])
                    for key in ("operation_id", "verified", "reason", "checked_fields")
                    if key in verification
                },
            }
        )
    return claim_observation_from_records(message, records)


def claim_observation_from_records(message: str, tasks: list[dict]) -> dict | None:
    """用同一口径复算新旧轨迹中已保存的完成表述观察。

    仅按句末标点、固定动作短语和显式订单号初筛；否定句、历史事实与跨句指代
    均留给人工核对。不写订单号或未命中固定完成词表的表述仍需逐条审计。

    Args:
        message: 模型原正文。
        tasks: 代码记录的写任务摘要，含 action、order_id、status 和 verification。

    Returns:
        观察字典，或固定完成词表未命中时的 None。unsupported_orders 中的
        action 为 None 表示无法从该句确定动作，不能用同单任意已完成任务支持。
        只有同订单、同动作、done 且最后一次 verified 为 True 才排除该候选；
        排除候选也不证明金额、到账或具体商品等正文细节正确。
    """
    matched = [word for word in COMPLETION_CLAIMS if word in message]
    if not matched:
        return None
    supported = {
        (task["order_id"], task["action"])
        for task in tasks
        if task["status"] == "done" and task["verification"].get("verified") is True
    }
    claims = []
    unsupported = []
    for segment in re.split(r"[。！？!?；;]", message):
        words = [word for word in matched if word in segment]
        if not words:
            continue
        orders = list(
            dict.fromkeys(
                "#" + match.group().lstrip("#").upper() for match in ORDER_PATTERN.finditer(segment)
            )
        )
        actions = [
            action
            for action, hints in ACTION_HINTS.items()
            if any(hint in segment for hint in hints)
        ]
        if any(word in segment for word in ("修改", "更改", "变更", "改为", "改成")):
            actions.extend(
                action
                for action, hints in MODIFICATION_HINTS.items()
                if any(hint in segment for hint in hints)
            )
        claim = {"text": segment.strip(), "matched": words, "orders": orders, "actions": actions}
        claims.append(claim)
        for order_id in orders:
            for action in actions or [None]:
                if (order_id, action) not in supported:
                    unsupported.append(
                        {
                            "order_id": order_id,
                            "action": action,
                            "matched": words,
                            "text": claim["text"],
                        }
                    )
    return {
        "message": message,
        "matched": matched,
        "tasks": deepcopy(tasks),
        "claims": claims,
        "unsupported_orders": unsupported,
    }
