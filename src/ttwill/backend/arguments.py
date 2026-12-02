"""业务工具的参数结构，供后端校验和网关生成模型工具定义。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Arguments(BaseModel):
    """按原字段类型接收一次业务请求。"""

    model_config = ConfigDict(extra="forbid", strict=True)


class EmailArguments(Arguments):
    """按邮箱查找唯一用户，并验证当前会话的身份。"""

    email: str = Field(description="用户邮箱")


class NameZipArguments(Arguments):
    """按姓名和邮编查找唯一用户，并验证当前会话的身份。"""

    first_name: str = Field(
        description=(
            "名（不含姓）。中文姓名姓在前、名在后；正例：吴静 → 姓“吴”、名“静”，"
            "司马迁 → 姓“司马”、名“迁”；反例：两栏都填“吴静”，或名填“吴静”"
        )
    )
    last_name: str = Field(
        description=(
            "姓。中文姓名姓在前，通常一个字，复姓两个字；"
            "正例：吴静 → 姓“吴”、名“静”；反例：两栏都填“吴静”，或姓、名填反"
        )
    )
    zip: str = Field(description="邮政编码")


class OrderArguments(Arguments):
    """读取订单详情。"""

    order_id: str = Field(description="订单 ID，包含开头的 #")


class ProductArguments(Arguments):
    """读取商品及其规格详情。"""

    product_id: str = Field(description="商品 ID")


class ItemArguments(Arguments):
    """读取单个商品规格详情。"""

    item_id: str = Field(description="商品规格 ID")


class UserArguments(Arguments):
    """读取当前已验证用户的账户详情。"""

    user_id: str = Field(description="已验证用户的 ID")


class CatalogArguments(Arguments):
    """列出商品名称与商品 ID 的对应关系。"""


class SearchProductsArguments(Arguments):
    """按结构化过滤条件、关键词和可选的用户画像检索商品规格。"""

    query: str = Field(
        default="",
        description="关键词检索词（品类、商品名称、特点或规格词），可为空以仅按过滤条件筛选",
    )
    category: str | None = Field(
        default=None,
        description="可选品类或商品名称过滤（如“无线耳机”“T恤”“咖啡机”）",
    )
    min_price: float | int | None = Field(
        default=None, ge=0, description="最低价格（人民币），不限则省略"
    )
    max_price: float | int | None = Field(
        default=None, ge=0, description="最高预算（人民币），不限则省略"
    )
    required_options: dict[str, str] | None = Field(
        default=None,
        description=(
            '必须满足的规格条件，键支持中文或英文属性名，例：{"颜色": "黑色", "防水": "IPX7"}'
        ),
    )
    excluded_options: dict[str, str] | None = Field(
        default=None,
        description='本次明确排除的规格条件，例：{"颜色": "蓝色"}',
    )
    in_stock_only: bool = Field(default=True, description="是否只返回有货规格，默认 True")
    use_profile: bool = Field(
        default=True,
        description=(
            "是否结合用户长期画像做召回、过滤与排序（本人自购场景默认必须保持 True，"
            "仅在用户明确表示为他人送礼/代买或要求忽略个人偏好时才传 False）"
        ),
    )
    limit: int = Field(default=8, ge=1, le=20, description="最多返回的候选规格数（1～20）")


class GetUserProfileArguments(Arguments):
    """读取当前已验证用户的结构化偏好画像。"""

    category: str | None = Field(
        default=None,
        description="可选品类过滤（返回该品类及跨品类 * 偏好）；省略则返回全部长期偏好",
    )
    include_session: bool = Field(
        default=False,
        description="是否包含仅限本次会话的临时条件，默认 False",
    )


class UpsertPreferenceArguments(Arguments):
    """增量记录、修正或删除当前已验证用户的一条结构化偏好。"""

    category: str = Field(
        min_length=1,
        description='适用品类名称（如“耳机”“T恤”）；跨品类偏好写 "*"',
    )
    attribute: str = Field(
        min_length=1,
        description="属性名称，支持中文或英文（如“佩戴方式”“color”“material”“price”）",
    )
    value: str = Field(
        min_length=1,
        description=(
            '偏好取值（如“入耳式”“蓝色”“棉”“<=1500”）；remove=True 时可用 "*" 删除该属性下全部取值'
        ),
    )
    polarity: Literal["prefer", "avoid"] = Field(
        default="prefer",
        description="偏好方向：prefer（偏好）或 avoid（明确排斥/避免）",
    )
    source: Literal["explicit", "purchase", "favorite", "browse", "return"] = Field(
        default="explicit",
        description="偏好来源：用户明确表达用 explicit，历史行为推断用对应类型",
    )
    evidence: str = Field(
        min_length=1,
        description="来源依据，如用户原话摘要或相关订单号，用于解释推荐与审计",
    )
    scope: Literal["long_term", "session"] = Field(
        default="long_term",
        description=(
            "适用范围：长期稳定偏好用 long_term；送礼或本次临时条件用 session，不要写入 long_term"
        ),
    )
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="可信度（0～1），省略时按来源自动赋予默认置信度",
    )
    remove: bool = Field(
        default=False,
        description="为 True 时删除匹配的已有偏好记录（如用户表示不再介意某项限制）",
    )


class CancelArguments(OrderArguments):
    """准备取消待发货订单，返回待确认详情。"""

    reason: Literal["no longer needed", "ordered by mistake"] = Field(
        description="取消原因：不再需要或误下单，使用对应英文值"
    )


class AddressArguments(Arguments):
    """地址的各组成字段。"""

    address1: str = Field(
        description="地址第一行，只写街道和门牌号，不含省市和房号，例：“中山路224号”"
    )
    address2: str = Field(
        description="地址第二行，写楼栋、单元或房间号，例：“491室”；无内容时传空字符串"
    )
    city: str = Field(description="城市，例：“北京市”")
    state: str = Field(description="省、直辖市或州，例：“北京市”")
    country: str = Field(description="国家，例：“中国”")
    zip: str = Field(description="邮政编码")


class OrderAddressArguments(AddressArguments, OrderArguments):
    """准备修改待发货订单的收货地址，返回待确认详情。"""


class UserAddressArguments(AddressArguments, UserArguments):
    """准备修改用户默认地址，返回待确认详情。"""


class PaymentArguments(OrderArguments):
    """准备修改待发货订单的支付方式，返回待确认详情。"""

    payment_method_id: str = Field(description="当前用户已有的支付方式 ID")


class ReturnArguments(PaymentArguments):
    """准备已送达订单的退货申请，返回待确认详情。"""

    item_ids: list[str] = Field(
        min_length=1, description="本次办理的完整商品规格清单，重复商品重复列出"
    )


class ExchangeArguments(ReturnArguments):
    """准备已送达订单的换货申请，返回待确认详情。"""

    new_item_ids: list[str] = Field(
        min_length=1, description="新规格清单，与 item_ids 按位置逐项对应"
    )


class ModifyItemsArguments(ExchangeArguments):
    """准备一次性修改待发货订单的商品规格，返回待确认详情。"""


class CreateOrderArguments(AddressArguments):
    """准备创建一笔新的待发货订单，返回待确认详情。"""

    item_ids: list[str] = Field(
        min_length=1,
        description="要购买的商品规格 item_id 列表；购买多件同一规格时重复列出",
    )
    payment_method_id: str = Field(description="当前用户已有的支付方式 ID")


ARGUMENT_MODELS: dict[str, type[Arguments]] = {
    "find_user_id_by_email": EmailArguments,
    "find_user_id_by_name_zip": NameZipArguments,
    "get_order_details": OrderArguments,
    "get_product_details": ProductArguments,
    "get_item_details": ItemArguments,
    "get_user_details": UserArguments,
    "list_all_product_types": CatalogArguments,
    "search_products": SearchProductsArguments,
    "get_user_profile": GetUserProfileArguments,
    "upsert_preference": UpsertPreferenceArguments,
    "cancel_pending_order": CancelArguments,
    "modify_pending_order_address": OrderAddressArguments,
    "modify_pending_order_items": ModifyItemsArguments,
    "modify_pending_order_payment": PaymentArguments,
    "modify_user_address": UserAddressArguments,
    "exchange_delivered_order_items": ExchangeArguments,
    "return_delivered_order_items": ReturnArguments,
    "create_order": CreateOrderArguments,
}


def validate_arguments(name: str, args: dict) -> dict:
    """按工具对应的参数模型校验请求。

    Args:
        name: ARGUMENT_MODELS 中登记的业务工具名称。
        args: 本次请求的参数字典，须包含模型要求的字段且不得添加额外字段。

    Returns:
        校验后导出的普通字典，保留参数模型定义的字段和类型。

    Raises:
        ValueError: name 未登记，或参数的字段、类型、取值不满足模型约束；
            参数校验错误的具体类型为 pydantic.ValidationError。
    """
    if name not in ARGUMENT_MODELS:
        raise ValueError(f"未知业务工具：{name}")
    return ARGUMENT_MODELS[name].model_validate(args).model_dump()
