"""验证完成表述只作候选观察，并按订单与动作核对代码任务事实。"""

from copy import deepcopy

import pytest

from ttwill.core.reply_observations import (
    claim_observation_from_records,
    reply_claim_observation,
)
from ttwill.core.tasks import Task


def write_task(action="return_delivered_order_items", status="done", verified=True):
    """构造指定动作、办理状态及最后核验结果的写任务。"""
    return Task(
        "task-1",
        "after_sales",
        action,
        "按用户意愿办理",
        order_id="#W5565470",
        status=status,
        facts=[{"verification": {"verified": verified, "operation_id": "op-1"}}],
    )


def test_actual_28_uncreated_third_return_is_candidate():
    """28 的原正文列出第三单并声称提交，但任务中没有该单，应留下候选。"""
    body = (
        "您的退货申请已提交成功：\n\n- 订单号：#W5565470\n"
        "- 退货商品：机械键盘、宠物床\n- 订单状态：退货申请中\n\n"
        "同订单的电热水壶不受影响。"
    )
    result = reply_claim_observation(body, [])
    assert result["message"] == body and result["matched"] == ["已提交"]
    assert result["unsupported_orders"][0]["order_id"] == "#W5565470"
    assert result["unsupported_orders"][0]["action"] == "return_delivered_order_items"


def test_verified_address_change_cannot_support_same_order_return():
    """同单已核验改址不能支持退货已提交，匹配必须同时满足动作。"""
    result = reply_claim_observation(
        "#W5565470 的退货申请已提交。", [write_task("modify_pending_order_address")]
    )
    assert result["unsupported_orders"][0]["action"] == "return_delivered_order_items"


@pytest.mark.parametrize(
    ("status", "verified", "supported"),
    [("done", True, True), ("done", False, False), ("pending_confirm", True, False)],
)
def test_support_requires_done_and_latest_successful_verification(status, verified, supported):
    """只有同单同动作且 done 与核验均成立时，才排除异常候选。"""
    result = reply_claim_observation(
        "#W5565470 的退货申请已提交。", [write_task(status=status, verified=verified)]
    )
    assert (result["unsupported_orders"] == []) is supported


def test_latest_failed_verification_overrides_old_success_and_observation_is_detached():
    """不拿旧核验支持当前表述，观察字段修改也不影响可信任务。"""
    task = write_task()
    task.facts.append({"verification": {"verified": False, "reason": "核验不符"}})
    before = deepcopy(task)
    result = reply_claim_observation("#W5565470 的退货申请已提交。", [task])
    assert result["unsupported_orders"]
    result["tasks"][0]["verification"]["reason"] = "观察侧修改"
    assert task == before


def test_negation_and_historical_claims_remain_candidates_for_manual_review():
    """否定句和历史事实不由简单词表裁决，均保留原文供人工排除。"""
    result = reply_claim_observation("旧订单 #W5565470 已取消；#W1234567 不是已退货。", [])
    assert result["matched"] == ["已取消", "已退货"]
    assert {(item["order_id"], item["action"]) for item in result["unsupported_orders"]} == {
        ("#W5565470", "cancel_pending_order"),
        ("#W1234567", "return_delivered_order_items"),
    }


def test_unbound_and_dictionary_missing_claims_are_explicit_limits():
    """无订单号只记录词表命中，词表外措辞不假装覆盖。"""
    result = reply_claim_observation("您的退货申请已提交。", [])
    assert result["claims"][0]["orders"] == [] and result["unsupported_orders"] == []
    assert reply_claim_observation("订单 #W5565470 正在提交；已从信用卡扣款。", []) is None


def test_unknown_action_cannot_borrow_any_verified_task_and_ids_are_normalized():
    """无法辨认动作时留下人工候选，不复用同单任意写任务的成功。"""
    result = reply_claim_observation("w5565470 已提交。", [write_task()])
    assert result["unsupported_orders"][0]["order_id"] == "#W5565470"
    assert result["unsupported_orders"][0]["action"] is None


def test_multiple_claims_keep_order_action_pairs_separate():
    """不同分句的改址和退货各按自己的订单动作核对。"""
    result = reply_claim_observation(
        "#W5565470 地址已修改；#W5565470 退货已提交。",
        [write_task("modify_pending_order_address")],
    )
    assert len(result["unsupported_orders"]) == 1
    assert result["unsupported_orders"][0]["action"] == "return_delivered_order_items"


def test_return_payment_destination_does_not_become_payment_modification():
    """退货原支付方式只是办理详情，不应当生成修改支付方式的动作候选。"""
    result = reply_claim_observation(
        "#W5565470 退货申请已提交，退款方式为原支付方式。", [write_task()]
    )
    assert result["claims"][0]["actions"] == ["return_delivered_order_items"]
    assert result["unsupported_orders"] == []


def test_read_only_tasks_are_not_execution_evidence_and_legacy_records_recompute():
    """只读任务不提供办理证据，新旧轨迹摘要可用相同入口复算。"""
    task = write_task("get_order_details")
    result = reply_claim_observation("#W5565470 退货已提交。", [task])
    assert result["tasks"] == [] and result["unsupported_orders"]
    assert claim_observation_from_records(result["message"], result["tasks"]) == result
