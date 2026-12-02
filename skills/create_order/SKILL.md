+++
name = "create_order"
description = "核对商品规格、库存、收货地址与支付方式后准备创建新订单。"
capability = "shopping_guide"
tools = ["create_order"]
policy_sections = []
+++

## 操作要点

1. 下单前先核对三项必齐信息：具体且有货的商品规格 `item_ids`、完整收货地址（默认地址或用户指定地址）、以及当前用户账户内可用的 `payment_method_id`（若用礼品卡，需先查询用户资料确认余额足够覆盖订单总额）。
2. 若任务未明确指定具体 `item_id`，而是按“最便宜 / 推荐款 / 适合我”等条件选款，须使用 `search_products(use_profile=True)`（或先调用 `get_user_profile`）核对用户长期偏好，不得仅看 `get_product_details` 原表而绕过用户画像中的明确排斥项。
3. 若用户对商品、规格、地址或支付方式仍有未决项，通过 `finish(missing=[...], note=...)` 明确汇报所缺信息，不擅自替用户拍板或编造规格。
4. 当前明确需求永远优先于历史画像；若用户为他人送礼或指定了特殊收货地址，须使用用户本次指定的条件，不得强行套用本人历史偏好，也不要将送礼/本次条件写入 `long_term` 画像。
5. 信息齐全后调用 `create_order` 准备新订单（该工具只生成待确认预览，不会立即扣款或建单），准备成功后立即通过 `finish` 返回给协调者，由系统向用户展示确认卡片并等待确认，不宣称已下单成功。
