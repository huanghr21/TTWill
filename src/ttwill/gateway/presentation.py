"""将已核对的准备记录与业务资料转换成用户可确认的办理摘要。"""

from collections import defaultdict, deque
from typing import Any

_ACTION_LABELS = {
    "find_user_id_by_email": "通过邮箱验证身份",
    "find_user_id_by_name_zip": "通过姓名与邮编验证身份",
    "get_order_details": "查询订单详情",
    "get_product_details": "查询商品详情",
    "get_item_details": "查询商品规格",
    "get_user_details": "查询账户详情",
    "list_all_product_types": "查询商品目录",
    "search_products": "检索商品",
    "get_user_profile": "读取用户画像",
    "upsert_preference": "更新用户画像",
    "cancel_pending_order": "取消订单",
    "modify_pending_order_address": "修改订单收货地址",
    "modify_pending_order_items": "修改订单商品规格",
    "modify_pending_order_payment": "修改订单支付方式",
    "modify_user_address": "修改账户默认地址",
    "return_delivered_order_items": "申请退货",
    "exchange_delivered_order_items": "申请换货",
    "create_order": "创建新订单",
}
_REASON_LABELS = {"no longer needed": "不再需要", "ordered by mistake": "误下单"}


def action_label(action: str) -> str:
    """取得业务动作的中文名称，未知动作保留原名。

    Args:
        action: 业务工具名称。

    Returns:
        固定中文动作名称；未登记时返回 action 原文。
    """
    return _ACTION_LABELS.get(action, action)


def operation_content(
    operation: dict,
    *,
    original_user: dict,
    original_order: dict | None = None,
    target_items: dict[str, dict] | None = None,
) -> str:
    """用原业务资料解释本次办理范围、资金变化与提交后的结果。

    Args:
        operation: 网关已核对归属与待确认状态的完整准备记录，保留后端参数和预览。
        original_user: 按当前身份读取的完整用户资料，用于支付方式和原默认地址。
        original_order: 订单动作的完整原订单，用于商品成交价、原地址与付款历史。
        target_items: 换货目标规格的查询结果，以原参数中的规格编号为键。

    Returns:
        中文办理摘要；商品和支付方式显示可读名称，退换货资金标注预计，
        只有本次新增的付款退款进入正文。源记录与业务资料保持不变。

    Raises:
        ValueError: 缺少原订单、原条目与参数不匹配，或预览不保留原付款历史前缀。
    """
    action, args, preview = operation["action"], operation["args"], operation["preview"]
    if action == "create_order":
        heading = f"请确认：{action_label(action)}（新订单 {preview['order_id']}）"
        payment_entry = preview["payment_history"][0]
        payment_text = _payment(original_user, payment_entry["payment_method_id"])
        lines = [
            *[f"商品：{_item(item)}" for item in preview["items"]],
            f"订单总额：{_money(payment_entry['amount'])}，从{payment_text}支付",
            f"收货地址：{_address(preview['address'])}",
            "提交后：将创建待发货订单；礼品卡支付将立即扣款",
        ]
        return "\n".join([heading, *(f"· {line}" for line in lines)])
    target = f"订单 {args['order_id']}" if "order_id" in args else "当前账户"
    heading = f"请确认：{action_label(action)}（{target}）"
    if action == "modify_user_address":
        lines = [f"地址：{_address(original_user['address'])} → {_address(preview['address'])}"]
    else:
        if original_order is None:
            raise ValueError("订单办理摘要需要完整原始订单")
        lines = _order_lines(action, args, preview, original_order, original_user, target_items)
    return "\n".join([heading, *(f"· {line}" for line in lines)])


def _order_lines(
    action: str,
    args: dict,
    preview: dict,
    order: dict,
    user: dict,
    target_items: dict[str, dict] | None,
) -> list[str]:
    """按订单动作组织本次变更，资金来源始终核对原付款历史。

    Args:
        action: 已准备的订单写动作名称。
        args: 后端保存的原始办理参数。
        preview: 后端准备出的完整预览。
        order: 尚未提交本操作的原订单。
        user: 当前身份的完整用户资料。
        target_items: 换货目标规格映射，其他动作不使用。

    Returns:
        不含内部编号或字段键的办理内容行。

    Raises:
        ValueError: 付款历史、商品条目或目标规格与准备请求不匹配。
    """
    transactions = _new_transactions(order, preview)
    if action == "modify_pending_order_address":
        return [
            f"地址：{_address(order['address'])} → {_address(preview['address'])}",
            "提交后：订单仍为待发货",
        ]
    if action == "cancel_pending_order":
        return [
            *[f"整单商品：{_item(item)}" for item in order["items"]],
            f"取消原因：{_REASON_LABELS[args['reason']]}",
            *[_transaction(entry, user) for entry in transactions],
            "提交后：订单将取消；礼品卡退款立即到账，其他退款在 5～7 个工作日到账",
        ]
    if action == "modify_pending_order_payment":
        return [
            f"订单金额：{_money(order['payment_history'][0]['amount'])}",
            *[_transaction(entry, user) for entry in transactions],
            "提交后：订单仍为待发货；原付款退回礼品卡立即到账，其他方式在 5～7 个工作日到账",
        ]
    if action == "modify_pending_order_items":
        pairs = _modified_items(args, order["items"], preview)
        return [
            *[f"商品：{_item(old)} → {_item(new)}" for old, new in pairs],
            *[_difference(entry, user) for entry in transactions],
            "提交后：订单仍为待发货；商品修改后，这个订单不能再修改或取消",
        ]
    selected = _selected_items(order["items"], args["item_ids"])
    if action == "return_delivered_order_items":
        amount = sum(item["price"] for item in selected)
        return [
            *[f"退货商品：{_item(item)}" for item in selected],
            f"预计退款：{_money(amount)}，退至{_payment(user, args['payment_method_id'])}",
            "提交后：订单将进入退货申请中；您将收到说明寄回方式的邮件",
        ]
    if action == "exchange_delivered_order_items":
        if target_items is None:
            raise ValueError("换货办理摘要需要目标规格资料")
        pairs = [
            (old, {**target_items[new_id], "name": old["name"]})
            for old, new_id in zip(selected, args["new_item_ids"], strict=True)
        ]
        difference = preview["exchange_price_difference"]
        entry = {
            "transaction_type": "payment" if difference > 0 else "refund",
            "amount": abs(difference),
            "payment_method_id": args["payment_method_id"],
        }
        return [
            *[f"换货商品：{_item(old)} → {_item(new)}" for old, new in pairs],
            _difference(entry, user, expected=True),
            "提交后：订单将进入换货申请中；您将收到说明寄回方式的邮件，无需另下新订单",
        ]
    raise ValueError(f"不支持的办理摘要动作：{action}")


def _new_transactions(order: dict, preview: dict) -> list[dict]:
    """核对原付款历史前缀后，按顺序保留本次新增记录及其重复次数。

    Args:
        order: 原订单，含原付款历史。
        preview: 准备预览，付款历史应从原历史追加而来。

    Returns:
        本次新增的付款退款记录；无新增资金记录时为空列表。

    Raises:
        ValueError: 预览付款历史不以完整原历史为前缀。
    """
    history = order["payment_history"]
    prepared = preview["payment_history"]
    if prepared[: len(history)] != history:
        raise ValueError("准备预览与原始付款历史不一致")
    return prepared[len(history) :]


def _selected_items(items: list[dict], item_ids: list[str]) -> list[dict]:
    """按请求选取原商品条目，重复规格逐件消耗，保留各自成交价。

    Args:
        items: 原订单的商品条目。
        item_ids: 请求中的原规格清单，重复编号表示购买数量。

    Returns:
        与请求顺序一致的原商品条目。

    Raises:
        ValueError: 请求商品或数量不在原订单中。
    """
    remaining = defaultdict(deque)
    for item in items:
        remaining[item["item_id"]].append(item)
    selected = []
    for item_id in item_ids:
        if not remaining[item_id]:
            raise ValueError("原始订单商品与准备参数不一致")
        selected.append(remaining[item_id].popleft())
    return selected


def _modified_items(args: dict, items: list[dict], preview: dict) -> list[tuple[dict, dict]]:
    """按原订单位置配对修改商品，避免混入订单中既有的目标规格。

    Args:
        args: 原规格与新规格按位置一一对应的准备参数。
        items: 原订单商品条目，保持购买顺序。
        preview: 后端预览，替换条目保持原订单位置。

    Returns:
        请求修改的原、新商品条目对，重复规格保留不同成交价。

    Raises:
        ValueError: 原商品数量或预览中的目标规格与请求不符。
    """
    positions = defaultdict(deque)
    for index, item in enumerate(items):
        positions[item["item_id"]].append(index)
    pairs = []
    for old_id, new_id in zip(args["item_ids"], args["new_item_ids"], strict=True):
        if not positions[old_id]:
            raise ValueError("原始订单商品与准备参数不一致")
        index = positions[old_id].popleft()
        new = preview["items"][index]
        if new["item_id"] != new_id:
            raise ValueError("修改后商品与准备参数不一致")
        pairs.append((items[index], new))
    return pairs


def _money(amount: float) -> str:
    """将业务金额格式化为带货币符号的两位小数。"""
    return f"¥{amount:.2f}"


def _text(value: Any) -> str:
    """把业务文字的实际换行合并为空格，保留引号和花括号。"""
    return " ".join(str(value).splitlines())


def _values(value: Any) -> list[str]:
    """按原顺序提取规格值，不输出字典键或容器的序列化表示。"""
    if isinstance(value, dict):
        return [text for item in value.values() for text in _values(item)]
    if isinstance(value, list):
        return [text for item in value for text in _values(item)]
    return [_text(value)] if value is not None and value != "" else []


def _item(item: dict) -> str:
    """将商品名称、规格值和该条目的单价组成可读说明。"""
    details = " / ".join(_values(item["options"]))
    name = _text(item["name"])
    return f"{name}{' ' + details if details else ''}（{_money(item['price'])}）"


def _address(address: dict) -> str:
    """按完整地址顺序保留六项办理字段，第二行为空时明确标注。"""
    fields = [address[key] for key in ("country", "state", "city", "address1")]
    fields.extend([address["address2"] or "（地址第二行空）", f"邮编 {address['zip']}"])
    return " / ".join(_text(value) for value in fields)


def _payment(user: dict, payment_id: str) -> str:
    """按已验证用户资料显示支付类型、卡尾号或礼品卡当前余额。

    Args:
        user: 当前用户的完整资料，含已经核对归属的支付方式。
        payment_id: 准备记录涉及的支付方式编号，仅用来查资料，不进入正文。

    Returns:
        信用卡品牌与尾号、礼品卡余额或 PayPal 名称。

    Raises:
        ValueError: 用户资料中的支付类型不属于现有三种支付方式。
    """
    payment = user["payment_methods"][payment_id]
    if payment["source"] == "gift_card":
        return f"礼品卡（余额 {_money(payment['balance'])}）"
    if payment["source"] == "paypal":
        return "PayPal"
    if payment["source"] == "credit_card":
        brand = {"visa": "Visa", "mastercard": "Mastercard", "amex": "American Express"}.get(
            payment["brand"].lower(), payment["brand"]
        )
        return f"信用卡（{_text(brand)} 尾号 {payment['last_four']}）"
    raise ValueError("不支持的支付方式类型")


def _transaction(entry: dict, user: dict) -> str:
    """分别展示每笔新增付款或退款，不用净额抵消两种支付方式。"""
    amount, payment = _money(entry["amount"]), _payment(user, entry["payment_method_id"])
    if entry["transaction_type"] == "payment":
        return f"付款：{amount}，从{payment}支付"
    return f"退款：{amount}，退至{payment}"


def _difference(entry: dict, user: dict, *, expected: bool = False) -> str:
    """区分补款、退款与零差价，预计换货也保留选定支付方式。

    Args:
        entry: 本次差价的方向、绝对金额与支付方式。
        user: 用于解释支付方式的当前用户资料。
        expected: 是否为尚未结算的预计换货差价。

    Returns:
        包含差价方向、两位金额及支付方式的完整中文说明。
    """
    label = "预计差价" if expected else "差价"
    amount, payment = _money(entry["amount"]), _payment(user, entry["payment_method_id"])
    if entry["amount"] == 0:
        return f"{label}：{amount}，无需补款或退款；差价支付方式：{payment}"
    if entry["transaction_type"] == "payment":
        return f"{label}：需补 {amount}，从{payment}支付"
    return f"{label}：退款 {amount}，退至{payment}"


def format_product_details(product: dict) -> dict:
    """在网关层为商品详情附加规格数量统计与逐行摘要，不修改后端原始结构。

    Args:
        product: 后端 get_product_details 返回的商品实体字典。

    Returns:
        包含原字段及新增 summary 字段的新字典；原字典不做修改。
    """
    enriched = dict(product)
    variants = product.get("variants") or {}
    total = len(variants)
    available_count = sum(1 for variant in variants.values() if variant.get("available"))
    out_of_stock = total - available_count
    lines = [f"有货可选 {available_count} 个（共 {total} 个规格，缺货 {out_of_stock} 个）："]
    for item_id, variant in variants.items():
        options = variant.get("options") or {}
        opts_text = " / ".join(f"{key}={val}" for key, val in options.items()) or "默认规格"
        price_text = _money(variant["price"]) if "price" in variant else "未知价格"
        stock_text = "有货" if variant.get("available") else "缺货"
        lines.append(f"- {item_id} | {opts_text} | {price_text} | {stock_text}")
    enriched["summary"] = "\n".join(lines)
    return enriched
