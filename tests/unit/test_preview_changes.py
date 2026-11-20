"""用真实 SQLite 验证办理摘要的读取边界、商品配对与资金来源。"""

import json
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path

import pytest

from ttwill.backend import BusinessError, RetailBackend, request_key
from ttwill.gateway import CallContext, SessionContext, ToolGateway
from ttwill.gateway.skills import SkillCatalog
from ttwill.tracing import Trace


@pytest.fixture
def retail_60_gateway(tmp_path: Path, skill_catalog: SkillCatalog) -> Iterator[ToolGateway]:
    """以中文开发题 60 的真实订单和商品构造小型业务库。

    Args:
        tmp_path: 本项测试独占的数据库及轨迹目录。
        skill_catalog: 覆盖全部写动作的测试政策目录。

    Yields:
        包含四件商品订单及所属用户的网关，结束时关闭业务库。
    """
    source = Path(__file__).resolve().parents[2] / "data/source/tau2_zh_retail.json"
    database = json.loads(source.read_text())["database"]
    order = database["orders"]["#W5061109"]
    user = deepcopy(database["users"][order["user_id"]])
    user["orders"] = [order["order_id"]]
    snapshot = {
        "users": {user["user_id"]: user},
        "orders": {order["order_id"]: order},
        "products": {
            item["product_id"]: database["products"][item["product_id"]] for item in order["items"]
        },
    }
    backend = RetailBackend(tmp_path / "business.sqlite")
    backend.initialize(snapshot)
    try:
        yield ToolGateway(backend, Trace(tmp_path / "run", "preview"), skill_catalog)
    finally:
        backend.close()


def prepare_earbuds(gateway: ToolGateway) -> dict:
    """按开发题 60 的参考动作准备耳机规格修改。

    Args:
        gateway: 已导入该题用户及订单的网关。

    Returns:
        后端准备记录，仍包含修改后全部四件商品的完整预览。
    """
    action = "modify_pending_order_items"
    return gateway.backend.prepare(
        "ming_zhu_4204",
        action,
        {
            "order_id": "#W5061109",
            "item_ids": ["3694871183"],
            "new_item_ids": ["6077640618"],
            "payment_method_id": "paypal_3742148",
        },
        request_key("earbuds", 1, action),
    )


def test_retail_60_only_shows_earbuds_and_current_refund_preserving_full_preview(
    retail_60_gateway: ToolGateway,
) -> None:
    """真实 60 题仅展示耳机和本次 96.25 退款，不混入历史付款或其他商品。"""
    gateway = retail_60_gateway
    operation = prepare_earbuds(gateway)
    before, snapshot = deepcopy(operation), gateway.backend.export_snapshot()
    context = CallContext(SessionContext("preview", "ming_zhu_4204"), "coordinator", "main")
    content = gateway.operation_content(context, operation)
    assert content.startswith("请确认：修改订单商品规格（订单 #W5061109）")
    assert "无线耳机 白色" in content and "¥1796.69） → 无线耳机 蓝色" in content
    assert "¥1700.44" in content and "差价：退款 ¥96.25，退至PayPal" in content
    assert all(
        value not in content
        for value in (
            "9236.01",
            "彩妆套装",
            "办公椅",
            "蓝牙音箱",
            "ming_zhu_4204",
            "3694871183",
            "6077640618",
            "paypal_3742148",
            "battery life",
            "water resistance",
            operation["operation_id"],
            operation["request_key"],
        )
    )
    reads = [entry for entry in gateway.records if entry["kind"] == "presentation_read"]
    assert [entry["action"] for entry in reads] == ["get_user_details", "get_order_details"]
    assert reads[0]["result"] == snapshot["users"]["ming_zhu_4204"]
    assert reads[1]["result"] == snapshot["orders"]["#W5061109"]
    assert operation == before and len(operation["preview"]["items"]) == 4
    assert gateway.get_operation(context, operation["operation_id"])["preview"] == before["preview"]
    assert gateway.backend.export_snapshot() == snapshot


def test_duplicate_modify_items_keep_each_original_price_and_exclude_existing_target(
    tmp_path: Path,
    seed_snapshot: dict,
    skill_catalog: SkillCatalog,
) -> None:
    """重复规格按原条目位置配对，不混入未修改的既有目标规格。"""
    original = deepcopy(seed_snapshot["orders"]["#W0000001"]["items"][0])
    existing = {**deepcopy(original), "item_id": "b", "price": 17.0, "options": {"颜色": "红"}}
    seed_snapshot["orders"]["#W0000001"]["items"] = [
        existing,
        {**original, "price": 19.0},
        original,
    ]
    backend = RetailBackend(tmp_path / "duplicates.sqlite")
    backend.initialize(seed_snapshot)
    gateway = ToolGateway(backend, Trace(tmp_path / "run", "duplicates"), skill_catalog)
    context = CallContext(SessionContext("duplicates", "u1"), "coordinator", "main")
    try:
        operation = backend.prepare(
            "u1",
            "modify_pending_order_items",
            {
                "order_id": "#W0000001",
                "item_ids": ["a", "a"],
                "new_item_ids": ["b", "b"],
                "payment_method_id": "card",
            },
            "duplicates",
        )
        content = gateway.operation_content(context, operation)
        assert "衬衫 蓝（¥19.00） → 衬衫 红（¥30.00）" in content
        assert "衬衫 蓝（¥20.00） → 衬衫 红（¥30.00）" in content
        assert "¥17.00" not in content and "差价：需补 ¥21.00" in content
        assert len(operation["preview"]["items"]) == 3
    finally:
        backend.close()


def test_exchange_reads_target_details_under_verified_identity(
    backend: RetailBackend,
    tmp_path: Path,
    skill_catalog: SkillCatalog,
) -> None:
    """换货预览不含新商品，网关读取目标规格后按原参数生成预计差价摘要。"""
    gateway = ToolGateway(backend, Trace(tmp_path / "run", "exchange"), skill_catalog)
    context = CallContext(SessionContext("exchange", "u1"), "coordinator", "main")
    operation = backend.prepare(
        "u1",
        "exchange_delivered_order_items",
        {
            "order_id": "#W0000002",
            "item_ids": ["a", "x"],
            "new_item_ids": ["b", "y"],
            "payment_method_id": "gift",
        },
        "exchange",
    )
    snapshot = backend.export_snapshot()
    content = gateway.operation_content(context, operation)
    assert "衬衫 蓝（¥20.00） → 衬衫 红（¥30.00）" in content
    assert "鞋 小（¥40.00） → 鞋 大（¥60.00）" in content
    assert "预计差价：需补 ¥30.00，从礼品卡（余额 ¥300.00）支付" in content
    reads = [entry for entry in gateway.records if entry["kind"] == "presentation_read"]
    assert [(entry["action"], entry["args"]) for entry in reads] == [
        ("get_user_details", {"user_id": "u1"}),
        ("get_order_details", {"order_id": "#W0000002"}),
        ("get_item_details", {"item_id": "b"}),
        ("get_item_details", {"item_id": "y"}),
    ]
    assert all(entry["user_id"] == "u1" for entry in reads)
    assert operation["preview"]["items"] == snapshot["orders"]["#W0000002"]["items"]
    assert backend.export_snapshot() == snapshot


@pytest.mark.parametrize("new_price", [20.0, 30.0])
def test_modify_difference_formats_small_decimals_and_zero_keeps_payment(
    tmp_path: Path,
    seed_snapshot: dict,
    skill_catalog: SkillCatalog,
    new_price: float,
) -> None:
    """零差价仍显示用户选定支付方式，浮点差价只显示两位小数。"""
    seed_snapshot["products"]["p1"]["variants"]["b"]["price"] = new_price
    seed_snapshot["orders"]["#W0000001"]["items"][0]["price"] = 20.0 if new_price == 20.0 else 29.65
    backend = RetailBackend(tmp_path / "difference.sqlite")
    backend.initialize(seed_snapshot)
    gateway = ToolGateway(backend, Trace(tmp_path / "run", "difference"), skill_catalog)
    context = CallContext(SessionContext("difference", "u1"), "coordinator", "main")
    try:
        operation = backend.prepare(
            "u1",
            "modify_pending_order_items",
            {
                "order_id": "#W0000001",
                "item_ids": ["a"],
                "new_item_ids": ["b"],
                "payment_method_id": "card",
            },
            "difference",
        )
        content = gateway.operation_content(context, operation)
        expected = "¥0.00，无需补款或退款" if new_price == 20.0 else "需补 ¥0.35"
        assert expected in content and "信用卡（Visa 尾号 1234）" in content
        assert "000000000" not in content and "card" not in content
    finally:
        backend.close()


def test_cancel_shows_all_items_and_only_outstanding_refunds(
    tmp_path: Path,
    seed_snapshot: dict,
    skill_catalog: SkillCatalog,
) -> None:
    """整单取消保留全部商品，仅列本次两个去向的未退净额。"""
    order = seed_snapshot["orders"]["#W0000001"]
    order["payment_history"] = [
        {"transaction_type": "payment", "amount": 50.0, "payment_method_id": "card"},
        {"transaction_type": "payment", "amount": 20.0, "payment_method_id": "gift"},
        {"transaction_type": "refund", "amount": 10.0, "payment_method_id": "card"},
    ]
    backend = RetailBackend(tmp_path / "cancel.sqlite")
    backend.initialize(seed_snapshot)
    gateway = ToolGateway(backend, Trace(tmp_path / "run", "cancel"), skill_catalog)
    context = CallContext(SessionContext("cancel", "u1"), "coordinator", "main")
    try:
        operation = backend.prepare(
            "u1",
            "cancel_pending_order",
            {"order_id": order["order_id"], "reason": "ordered by mistake"},
            "cancel",
        )
        content = gateway.operation_content(context, operation)
        assert content.count("整单商品：") == 2 and "取消原因：误下单" in content
        assert "退款：¥40.00，退至信用卡（Visa 尾号 1234）" in content
        assert "退款：¥20.00，退至礼品卡（余额 ¥300.00）" in content
        assert (
            content.count("· 退款：") == 2 and "¥50.00" not in content and "¥10.00" not in content
        )
    finally:
        backend.close()


@pytest.mark.parametrize("user_id", [None, "other-user"])
def test_operation_presentation_checks_owner_before_any_business_read(
    retail_60_gateway: ToolGateway,
    user_id: str | None,
) -> None:
    """未验证身份或外部操作的归属检查先于用户、订单和规格资料读取。"""
    gateway = retail_60_gateway
    context = CallContext(SessionContext("preview", user_id), "coordinator", "main")
    with pytest.raises(BusinessError):
        gateway.operation_content(context, prepare_earbuds(gateway))
    assert not any(entry["kind"] == "presentation_read" for entry in gateway.records)


@pytest.mark.parametrize("inactive", ["rejected", "expired", "committed"])
def test_inactive_operation_cannot_be_shown_as_current_card(
    retail_60_gateway: ToolGateway,
    inactive: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """拒绝、过期或已提交操作不读取展示资料，也不能沿用旧卡片。"""
    gateway = retail_60_gateway
    context = CallContext(SessionContext("preview", "ming_zhu_4204"), "coordinator", "main")
    operation = prepare_earbuds(gateway)
    if inactive == "rejected":
        gateway.reject(context, operation["operation_id"], "用户撤销")
    elif inactive == "expired":
        monkeypatch.setattr(gateway.backend, "clock", lambda: operation["expires_at"])
    else:
        gateway.commit(context, operation["operation_id"], operation["args"])
    with pytest.raises(BusinessError, match="待确认"):
        gateway.operation_content(context, operation)
    assert not any(entry["kind"] == "presentation_read" for entry in gateway.records)


def test_presentation_read_failure_is_recorded_and_does_not_modify_business_data(
    retail_60_gateway: ToolGateway,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """展示资料查询失败时保留真实失败轨迹，不生成不完整摘要或修改业务库。"""
    gateway = retail_60_gateway
    context = CallContext(SessionContext("preview", "ming_zhu_4204"), "coordinator", "main")
    operation = prepare_earbuds(gateway)
    snapshot = gateway.backend.export_snapshot()

    def fail_query(user_id: str, action: str, args: dict) -> dict:
        """模拟身份限定业务资料查询失败。"""
        raise BusinessError("资料无法读取", "not_found")

    monkeypatch.setattr(gateway.backend, "query", fail_query)
    with pytest.raises(BusinessError, match="资料无法读取"):
        gateway.operation_content(context, operation)
    assert gateway.records[-1]["kind"] == "presentation_read"
    assert gateway.records[-1]["status"] == "failed" and "result" not in gateway.records[-1]
    assert gateway.backend.export_snapshot() == snapshot


def test_card_text_never_replaces_complete_preview_parameter_check(
    retail_60_gateway: ToolGateway,
) -> None:
    """卡片裁剪不改变提交参数核对，修改请求被拒后仍可用原请求提交并真实核验。"""
    gateway = retail_60_gateway
    context = CallContext(SessionContext("preview", "ming_zhu_4204"), "coordinator", "main")
    operation = prepare_earbuds(gateway)
    gateway.operation_content(context, operation)
    changed = {**operation["args"], "payment_method_id": "fake-payment"}
    with pytest.raises(BusinessError) as failure:
        gateway.commit(context, operation["operation_id"], changed)
    assert failure.value.code == "parameter_mismatch"
    committed = gateway.commit(context, operation["operation_id"], operation["args"])
    assert committed["result"] == operation["preview"]
    assert gateway.verify_operation(context, operation["operation_id"])["verified"] is True
