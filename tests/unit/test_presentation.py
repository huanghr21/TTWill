"""验证七种确认摘要的范围、资金、可读参数及原始资料不变。"""

from copy import deepcopy

import pytest

from ttwill.backend import request_key
from ttwill.gateway.presentation import action_label, operation_content

ADDRESS = {
    "address1": "新街道 18 号",
    "address2": "2 单元 301",
    "city": "苏州",
    "state": "江苏",
    "country": "中国",
    "zip": "215000",
}


def render(backend, operation: dict) -> str:
    """为纯展示函数读取与网关相同的完整身份资料。

    Args:
        backend: 本项测试的真实 SQLite 后端。
        operation: 当前用户 u1 的准备记录。

    Returns:
        使用原用户、原订单及所需目标规格生成的卡片正文。
    """
    args = operation["args"]
    user = backend.query("u1", "get_user_details", {"user_id": "u1"})
    order = (
        backend.query("u1", "get_order_details", {"order_id": args["order_id"]})
        if "order_id" in args
        else None
    )
    targets = (
        {
            item_id: backend.query("u1", "get_item_details", {"item_id": item_id})
            for item_id in args["new_item_ids"]
        }
        if operation["action"] == "exchange_delivered_order_items"
        else None
    )
    return operation_content(
        operation, original_user=user, original_order=order, target_items=targets
    )


@pytest.mark.parametrize(
    ("action", "args", "expected", "excluded"),
    [
        (
            "cancel_pending_order",
            {"order_id": "#W0000001", "reason": "no longer needed"},
            [
                "整单商品：衬衫 蓝（¥20.00）",
                "整单商品：鞋 小（¥40.00）",
                "取消原因：不再需要",
                "退款：¥60.00，退至信用卡（Visa 尾号 1234）",
                "订单将取消",
                "5～7 个工作日",
            ],
            ["付款：", "预计退款"],
        ),
        (
            "modify_pending_order_address",
            {"order_id": "#W0000001", **ADDRESS},
            ["原地址", "200000", "→", *ADDRESS.values(), "订单仍为待发货"],
            ["信用卡", "¥", "衬衫"],
        ),
        (
            "modify_pending_order_items",
            {
                "order_id": "#W0000001",
                "item_ids": ["a"],
                "new_item_ids": ["b"],
                "payment_method_id": "gift",
            },
            [
                "商品：衬衫 蓝（¥20.00） → 衬衫 红（¥30.00）",
                "需补 ¥10.00",
                "礼品卡（余额 ¥300.00）",
                "不能再修改或取消",
            ],
            ["鞋", "¥60.00", "预计差价"],
        ),
        (
            "modify_pending_order_payment",
            {"order_id": "#W0000001", "payment_method_id": "gift"},
            [
                "订单金额：¥60.00",
                "付款：¥60.00，从礼品卡（余额 ¥300.00）支付",
                "退款：¥60.00，退至信用卡（Visa 尾号 1234）",
                "订单仍为待发货",
            ],
            ["衬衫", "鞋", "预计"],
        ),
        (
            "modify_user_address",
            {"user_id": "u1", **ADDRESS},
            ["当前账户", "原地址", "200000", "→", *ADDRESS.values()],
            ["u1@example.com", "1234", "¥300.00", "#W0000001"],
        ),
        (
            "return_delivered_order_items",
            {"order_id": "#W0000002", "item_ids": ["a"], "payment_method_id": "card"},
            [
                "退货商品：衬衫 蓝（¥20.00）",
                "预计退款：¥20.00，退至信用卡（Visa 尾号 1234）",
                "退货申请中",
                "说明寄回方式的邮件",
            ],
            ["鞋", "¥60.00", "已退款", "到账"],
        ),
        (
            "exchange_delivered_order_items",
            {
                "order_id": "#W0000002",
                "item_ids": ["a"],
                "new_item_ids": ["b"],
                "payment_method_id": "gift",
            },
            [
                "换货商品：衬衫 蓝（¥20.00） → 衬衫 红（¥30.00）",
                "预计差价：需补 ¥10.00",
                "礼品卡（余额 ¥300.00）",
                "换货申请中",
                "无需另下新订单",
            ],
            ["鞋", "¥60.00", "已扣款"],
        ),
    ],
)
def test_seven_actions_show_readable_complete_request_and_only_current_change(
    backend, action: str, args: dict, expected: list[str], excluded: list[str]
) -> None:
    """七种动作保留可读办理参数，仅展示选定范围与本次金额，且不修改来源。"""
    operation = backend.prepare("u1", action, args, request_key("display", 1, action))
    before = deepcopy(operation)
    snapshot = backend.export_snapshot()
    content = render(backend, operation)
    target = f"订单 {args['order_id']}" if "order_id" in args else "当前账户"
    assert content.startswith(f"请确认：{action_label(action)}（{target}）\n")
    assert all(text in content for text in expected)
    assert all(text not in content for text in excluded)
    assert all(
        text not in content
        for text in (
            "payment_method_id",
            "item_ids",
            "product_id",
            "item_id",
            "颜色",
            "尺码",
            "operation_id",
            "request_key",
            "u1",
            "{",
            "}",
            "[",
            "]",
            "已完成",
            "办理成功",
            "已到账",
        )
    )
    assert operation["operation_id"] not in content and operation["request_key"] not in content
    assert operation == before
    assert backend.export_snapshot() == snapshot


def test_payment_change_retains_both_legs_and_original_order(backend) -> None:
    """修改支付方式分别展示新付款和原退款，保留交易方向与后端顺序。"""
    operation = backend.prepare(
        "u1",
        "modify_pending_order_payment",
        {"order_id": "#W0000001", "payment_method_id": "gift"},
        "payment-change",
    )
    content = render(backend, operation)
    assert content.index("· 付款：") < content.index("· 退款：")
    assert content.count("¥60.00") == 3
    assert len(operation["preview"]["payment_history"]) == 3


def test_identical_new_transaction_is_not_removed_as_historical_duplicate(seed_snapshot) -> None:
    """与历史付款完全相同的本次补款仍须显示，不能用集合求差。"""
    user = seed_snapshot["users"]["u1"]
    order = deepcopy(seed_snapshot["orders"]["#W0000001"])
    order["payment_history"][0]["amount"] = 20.0
    preview = deepcopy(order)
    preview["items"][0].update(item_id="b", price=40.0, options={"颜色": "红"})
    preview["payment_history"].append(deepcopy(order["payment_history"][0]))
    operation = {
        "action": "modify_pending_order_items",
        "args": {
            "order_id": order["order_id"],
            "item_ids": ["a"],
            "new_item_ids": ["b"],
            "payment_method_id": "card",
        },
        "preview": preview,
    }
    content = operation_content(operation, original_user=user, original_order=order)
    assert "差价：需补 ¥20.00，从信用卡（Visa 尾号 1234）支付" in content
    assert content.count("差价：") == 1


def test_history_prefix_mismatch_cannot_render_a_misleading_card(backend) -> None:
    """付款历史不再是原历史的追加时拒绝生成可能错误的资金摘要。"""
    operation = backend.prepare(
        "u1",
        "cancel_pending_order",
        {"order_id": "#W0000001", "reason": "ordered by mistake"},
        "cancel",
    )
    operation["preview"]["payment_history"][0]["amount"] = 999.0
    with pytest.raises(ValueError, match="付款历史"):
        render(backend, operation)


@pytest.mark.parametrize("difference", [-10.0, 0.0, 10.0])
def test_exchange_uses_prepared_difference_and_always_names_payment(
    seed_snapshot: dict, difference: float
) -> None:
    """换货差价按准备记录标预计，正负零三种方向都保留支付参数的可读说明。"""
    user = seed_snapshot["users"]["u1"]
    order = seed_snapshot["orders"]["#W0000002"]
    preview = {**deepcopy(order), "exchange_price_difference": difference}
    operation = {
        "action": "exchange_delivered_order_items",
        "args": {
            "order_id": order["order_id"],
            "item_ids": ["a"],
            "new_item_ids": ["b"],
            "payment_method_id": "gift",
        },
        "preview": preview,
    }
    targets = {"b": seed_snapshot["products"]["p1"]["variants"]["b"]}
    content = operation_content(
        operation, original_user=user, original_order=order, target_items=targets
    )
    assert "预计差价：" in content and "礼品卡（余额 ¥300.00）" in content
    expected = (
        "退款 ¥10.00"
        if difference < 0
        else "需补 ¥10.00"
        if difference > 0
        else "¥0.00，无需补款或退款"
    )
    assert expected in content
    assert all(text not in content for text in ("已退款", "已支付", "已扣款"))


def test_exchange_pairs_by_original_arguments_not_independently_sorted_preview(
    seed_snapshot,
) -> None:
    """跨商品的换货原参数与两个预览排序不同，仍保持每件正确的新旧规格配对。"""
    user = seed_snapshot["users"]["u1"]
    order = deepcopy(seed_snapshot["orders"]["#W0000002"])
    order["items"][0]["item_id"] = "z-old-shirt"
    order["items"][1]["item_id"] = "a-old-shoe"
    targets = {
        "b-new-shirt": {"price": 30.0, "options": {"color-key": "红"}},
        "y-new-shoe": {"price": 60.0, "options": {"size-key": "大"}},
    }
    operation = {
        "action": "exchange_delivered_order_items",
        "args": {
            "order_id": order["order_id"],
            "item_ids": ["z-old-shirt", "a-old-shoe"],
            "new_item_ids": ["b-new-shirt", "y-new-shoe"],
            "payment_method_id": "card",
        },
        "preview": {
            **deepcopy(order),
            "exchange_items": ["a-old-shoe", "z-old-shirt"],
            "exchange_new_items": ["b-new-shirt", "y-new-shoe"],
            "exchange_price_difference": 30.0,
        },
    }
    content = operation_content(
        operation, original_user=user, original_order=order, target_items=targets
    )
    assert "衬衫 蓝（¥20.00） → 衬衫 红（¥30.00）" in content
    assert "鞋 小（¥40.00） → 鞋 大（¥60.00）" in content
    assert all(text not in content for text in (*targets, "z-old-shirt", "color-key", "size-key"))


def test_return_repeated_items_preserves_purchase_prices_and_selected_quantity(
    seed_snapshot,
) -> None:
    """同规格买入价不同，退货只合计所退两件，不带入同单第三件或其他商品。"""
    order = deepcopy(seed_snapshot["orders"]["#W0000002"])
    item = order["items"][0]
    order["items"] = [{**item, "price": 19.0}, item, {**item, "price": 18.0}, order["items"][1]]
    operation = {
        "action": "return_delivered_order_items",
        "args": {
            "order_id": order["order_id"],
            "item_ids": ["a", "a"],
            "payment_method_id": "gift",
        },
        "preview": deepcopy(order),
    }
    content = operation_content(
        operation, original_user=seed_snapshot["users"]["u1"], original_order=order
    )
    assert content.count("退货商品：") == 2
    assert "¥19.00" in content and "¥20.00" in content and "预计退款：¥39.00" in content
    assert "¥18.00" not in content and "鞋" not in content


def test_nested_specs_and_address_punctuation_are_readable_without_internal_keys(
    seed_snapshot,
) -> None:
    """规格只取叶值，地址中的引号花括号属于业务文字而非 JSON 痕迹。"""
    user = seed_snapshot["users"]["u1"]
    address = {**ADDRESS, "address1": '新街道 "东门" {A} 18 号', "address2": "2 单元\n301 室"}
    operation = {
        "action": "modify_user_address",
        "args": {"user_id": "u1", **address},
        "preview": {"address": address},
    }
    content = operation_content(operation, original_user=user)
    assert '新街道 "东门" {A} 18 号' in content and "2 单元 301 室" in content
    assert '\\"' not in content and "\\n" not in content and len(content.splitlines()) == 2
    order = deepcopy(seed_snapshot["orders"]["#W0000002"])
    order["items"][0]["options"] = {
        "private-key": {"图案-key": '文字 "A"', "附加-key": ["袋", "卡"]}
    }
    operation = {
        "action": "return_delivered_order_items",
        "args": {"order_id": order["order_id"], "item_ids": ["a"], "payment_method_id": "card"},
        "preview": deepcopy(order),
    }
    content = operation_content(operation, original_user=user, original_order=order)
    assert (
        '文字 "A" / 袋 / 卡' in content
        and "private-key" not in content
        and "附加-key" not in content
    )


def test_order_summary_requires_original_order(backend) -> None:
    """缺少原订单时不能用已准备的修改结果猜测原地址、商品或资金。"""
    operation = backend.prepare(
        "u1",
        "cancel_pending_order",
        {"order_id": "#W0000001", "reason": "no longer needed"},
        "cancel",
    )
    with pytest.raises(ValueError, match="完整原始订单"):
        operation_content(
            operation, original_user=backend.query("u1", "get_user_details", {"user_id": "u1"})
        )


def test_read_action_labels_and_unknown_action_fallback() -> None:
    """查询名称保持中文，未知动作名称保留原名便于识别。"""
    assert action_label("get_order_details") == "查询订单详情"
    assert action_label("get_product_details") == "查询商品详情"
    assert action_label("get_user_details") == "查询账户详情"
    assert action_label("future_action") == "future_action"
