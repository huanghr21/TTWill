"""声明订单服务与售后能力的职责、工具范围和 Skill 目录。"""

from ttwill.core.capabilities import Capability, CapabilityRegistry
from ttwill.gateway import CAPABILITY_TOOLS
from ttwill.gateway.skills import SkillCatalog


def build_registry(skills: SkillCatalog) -> CapabilityRegistry:
    """注册共享工具循环的两种零售能力。

    Args:
        skills: 已加载的政策与 Skill 目录，提供各能力的可用 Skill 名称。

    Returns:
        含 order_service 和 after_sales 的能力注册表；工具集合引用网关定义。
    """
    registry = CapabilityRegistry()
    for name, description, prompt in (
        (
            "order_service",
            "查询订单和用户资料，取消或修改待发货订单，修改用户地址。",
            "你负责订单服务。根据任务先查询真实订单与用户资料，按需加载相关 Skill，"
            "补齐操作所需信息后准备操作。汇总同一订单同类商品后一次准备。"
            "修改商品会限制后续修改，按 Skill 安排顺序。",
        ),
        (
            "after_sales",
            "查询已送达订单，判断退换货条件，按订单汇总完整的商品清单并准备退货或换货申请。",
            "你负责退换货。查询订单和商品事实，加载对应 Skill 后判断可办条件。"
            "同一订单中同类诉求的商品先汇总，再一次准备退货或换货。"
            "缺少商品清单、退款去向或替换规格时明确报告所缺信息。",
        ),
        (
            "shopping_guide",
            "检索与比较商品、结合或更新结构化用户偏好画像，"
            "并在规格、地址与支付方式明确后准备创建新订单。",
            "你负责商品导购与下单准备。使用 search_products "
            "按结构化过滤条件、关键词和画像检索真实商品，"
            "绝不编造价格、规格或库存；当前明确需求永远优先于历史画像，"
            "送礼或临时条件不写入长期画像。"
            "下单前加载 create_order Skill，核对有货规格、完整收货地址"
            "与支付方式（含礼品卡余额），缺少信息时通过 finish(missing=...) "
            "明确说明，信息齐全后调用 create_order 准备确认卡片。",
        ),
    ):
        registry.register(
            Capability(
                name=name,
                description=description,
                prompt=prompt,
                skills=tuple(entry["name"] for entry in skills.catalog(name)),
                tools=CAPABILITY_TOOLS[name],
            )
        )
    return registry
