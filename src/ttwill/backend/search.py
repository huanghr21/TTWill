"""商品结构化过滤、词法召回与画像融合排序。"""

import math
import re
from collections import Counter
from typing import Any

# 中文常见属性名到商品库英文属性键的映射，统一支持中英文检索与画像对齐。
ATTRIBUTE_ALIASES: dict[str, str] = {
    "颜色": "color",
    "色系": "color",
    "外观颜色": "color",
    "材质": "material",
    "面料": "material",
    "材料": "material",
    "尺码": "size",
    "尺寸": "size",
    "码数": "size",
    "规格尺寸": "size",
    "容量": "capacity",
    "体积": "capacity",
    "类型": "type",
    "佩戴方式": "type",
    "款式": "type",
    "种类": "type",
    "存储": "storage",
    "存储容量": "storage",
    "硬盘": "storage",
    "屏幕": "screen size",
    "屏幕尺寸": "screen size",
    "功能": "features",
    "特点": "features",
    "特性": "features",
    "连接": "connectivity",
    "连接方式": "connectivity",
    "分辨率": "resolution",
    "像素": "resolution",
    "防水": "water resistance",
    "防水等级": "water resistance",
    "长度": "length",
    "续航": "battery life",
    "电池续航": "battery life",
    "轴体": "switch type",
    "手感": "switch type",
    "背光": "backlight",
    "通风": "ventilation",
    "板面材质": "deck material",
    "图案": "design",
    "设计": "design",
    "亮度": "brightness",
    "重量": "weight range",
    "重量范围": "weight range",
    "套装类型": "set type",
    "高度": "height",
    "片数": "pieces",
    "主题": "theme",
    "难度": "difficulty level",
    "处理器": "processor",
    "cpu": "processor",
    "内存": "ram",
    "运行内存": "ram",
    "压力": "pressure",
    "表带": "band material",
    "表带材质": "band material",
    "显示屏": "display",
    "面板": "display",
    "炉灶兼容": "stovetop compatibility",
    "隔层": "compartment",
    "变焦": "zoom",
    "扶手": "armrest",
    "椅背高度": "backrest height",
    "肤色": "skin tone",
    "套装规格": "kit size",
    "品牌": "brand",
    "尘袋": "bagged/bagless",
    "领型": "style",
    "风格": "style",
    "电源": "power source",
    "供电方式": "power source",
    "适用面积": "room size",
    "房间大小": "room size",
    "滤网": "filter type",
    "滤网类型": "filter type",
    "香调": "scent family",
    "性别": "gender",
    "兼容": "compatibility",
    "件数": "piece count",
    "镜框颜色": "frame color",
    "镜片颜色": "lens color",
    "镜片类型": "lens type",
    "镜框材质": "frame material",
    "表盘颜色": "dial color",
    "档位": "speed settings",
    "电池类型": "battery type",
    "传感器": "sensor type",
    "输出接口": "output",
    "视角": "field of view",
    "直径": "diameter",
    "拉链": "zipper",
    "色温": "color temperature",
    "倾斜方式": "tilt mechanism",
    "鞋底": "sole",
    "封面": "cover type",
    "厚度": "thickness",
    "车架尺寸": "frame size",
    "价格": "price",
    "预算": "price",
}

# 互补或近似属性键，便于用户说“防水”时同时命中 waterproof 与 water resistance。
RELATED_ATTRIBUTE_KEYS: dict[str, tuple[str, ...]] = {
    "water resistance": ("water resistance", "waterproof"),
    "waterproof": ("waterproof", "water resistance"),
    "ram": ("ram", "RAM"),
    "band material": ("band material", "strap material"),
    "strap material": ("strap material", "band material"),
    "color": ("color", "frame color", "dial color", "lens color"),
    "material": ("material", "frame material", "deck material", "strap material", "band material"),
    "type": ("type", "style", "set type", "lens type", "filter type", "switch type"),
    "size": ("size", "screen size", "room size", "kit size", "frame size"),
}

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)?|[\u4e00-\u9fff]+")
_PRICE_CONSTRAINT_PATTERN = re.compile(r"^(<=|>=|<|>)\s*(\d+(?:\.\d+)?)$")
_NEGATIVE_PREFIXES = ("非", "不", "无", "免")


def canonical_attribute(name: str) -> str:
    """将中英文属性名归一化为标准属性键，便于检索过滤与画像去重。

    Args:
        name: 用户、模型或商品库给出的属性名称。

    Returns:
        去空白并映射后的小写标准属性键。
    """
    cleaned = name.strip()
    lowered = cleaned.casefold()
    if cleaned in ATTRIBUTE_ALIASES:
        return ATTRIBUTE_ALIASES[cleaned]
    if lowered in ATTRIBUTE_ALIASES:
        return ATTRIBUTE_ALIASES[lowered]
    return lowered


def _tokenize(text: str) -> list[str]:
    """切分中英文检索词，保留英文/数字词与中文短词及二字滑窗。

    Args:
        text: 商品名称、规格文本或查询词。

    Returns:
        归一化小写词元列表，用于 BM25 词法打分。
    """
    tokens: list[str] = []
    for chunk in _TOKEN_PATTERN.findall(text.casefold()):
        if chunk.isascii():
            tokens.append(chunk)
        else:
            tokens.append(chunk)
            if len(chunk) >= 2:
                tokens.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
    return tokens


def _category_matches(product_name: str, target_category: str | None) -> bool:
    """判断商品名称是否符合目标品类或通配符 *。"""
    if not target_category or target_category.strip() == "*":
        return True
    name = product_name.casefold().strip()
    target = target_category.casefold().strip()
    return target in name or name in target


def _option_values_for_attribute(options: dict[str, Any], attribute: str) -> list[str]:
    """按标准属性键及其关联键提取规格中的全部文本取值。"""
    canon = canonical_attribute(attribute)
    keys = {k.casefold() for k in RELATED_ATTRIBUTE_KEYS.get(canon, (canon,))}
    exact: list[str] = []
    related: list[str] = []
    for key, val in options.items():
        key_canon = canonical_attribute(key)
        text = str(val).strip()
        if key_canon == canon or key.casefold() == canon:
            exact.append(text)
        elif key.casefold() in keys or key_canon in keys:
            related.append(text)
    return exact if exact else related


def _is_negative_term(text: str) -> bool:
    """判断规格值是否为否定词（排除“不锈钢”等含“不”字的材质名词）。"""
    if text.startswith("不锈钢"):
        return False
    return text.startswith(_NEGATIVE_PREFIXES)


def _value_matches(actual: str, expected: str) -> bool:
    """判断规格值是否满足预期取值，支持子串匹配与常见防水/否定语义。"""
    act = actual.casefold().strip()
    exp = expected.casefold().strip()
    if not exp:
        return True
    if exp == act:
        return True
    # 仅将“非X”（如“非入耳式”“非偏光”）解释为排除正向值 X 的补集语义。
    if exp.startswith("非"):
        positive = exp[1:].strip()
        if positive and act == positive:
            return False
        return exp in act or (bool(positive) and positive not in act)
    if _is_negative_term(act) and not _is_negative_term(exp):
        return False
    if exp == "防水":
        return act in {"是", "防水"} or act.startswith("ipx")
    if exp in {"是", "支持", "有"}:
        return act not in {"否", "无", "不防水", "无连接功能", "无背光", "无扶手", "无尘袋"}
    return exp in act


def _matches_price_expression(price: float, expression: str) -> bool:
    """校验价格是否满足 <=1500 等画像价格约束表达式。"""
    match = _PRICE_CONSTRAINT_PATTERN.match(expression.strip())
    if not match:
        return False
    op, bound_text = match.groups()
    bound = float(bound_text)
    if op == "<=":
        return price <= bound
    if op == "<":
        return price < bound
    if op == ">=":
        return price >= bound
    return price > bound


def _variant_matches_preference(
    product_name: str, variant: dict[str, Any], preference: dict[str, Any]
) -> bool:
    """判断单个商品规格是否命中一条结构化画像偏好。"""
    if not _category_matches(product_name, preference.get("category")):
        return False
    attr = canonical_attribute(str(preference.get("attribute", "")))
    value = str(preference.get("value", "")).strip()
    if not attr or not value:
        return False
    if attr == "price":
        return _matches_price_expression(float(variant["price"]), value)
    values = _option_values_for_attribute(variant.get("options") or {}, attr)
    return any(_value_matches(actual, value) for actual in values)


def _current_overrides_avoid(
    preference: dict[str, Any],
    query: str,
    required_options: dict[str, str],
) -> bool:
    """检查当前明确需求是否覆盖历史排斥偏好（当前明确需求永远优先于画像）。"""
    pref_attr = canonical_attribute(str(preference.get("attribute", "")))
    pref_val = str(preference.get("value", "")).strip().casefold()
    if not pref_val:
        return False
    for req_key, req_val in required_options.items():
        if canonical_attribute(req_key) == pref_attr and _value_matches(req_val, pref_val):
            return True
    q = query.casefold()
    if pref_val and pref_val in q:
        # 检查查询里是不是在表达“不要/非/排除 + pref_val”。
        idx = q.find(pref_val)
        prefix = q[max(0, idx - 3) : idx]
        if not any(neg in prefix for neg in ("不要", "别要", "不选", "排除", "非", "不买")):
            return True
    return False


def _matches_option_constraints(
    options: dict[str, Any],
    required_options: dict[str, str],
    excluded_options: dict[str, str],
) -> bool:
    """核对当前请求的必选与必排结构化规格条件。"""
    for key, expected in required_options.items():
        values = _option_values_for_attribute(options, key)
        if not values or not any(_value_matches(actual, expected) for actual in values):
            return False
    for key, forbidden in excluded_options.items():
        values = _option_values_for_attribute(options, key)
        if any(_value_matches(actual, forbidden) for actual in values):
            return False
    return True


def _variant_document(product: dict[str, Any], variant: dict[str, Any]) -> str:
    """将商品名称与全部规格值拼为词法检索文档。"""
    parts = [str(product.get("name", ""))]
    for key, value in (variant.get("options") or {}).items():
        parts.append(str(key))
        parts.append(str(value))
    return " ".join(parts)


def _bm25_scores(docs: list[tuple[str, list[str]]], query_tokens: list[str]) -> dict[str, float]:
    """在候选规格集合上计算轻量 BM25 词法相关度分数。"""
    if not docs or not query_tokens:
        return {doc_id: 0.0 for doc_id, _ in docs}
    n_docs = len(docs)
    avgdl = sum(len(tokens) for _, tokens in docs) / max(n_docs, 1)
    df: Counter[str] = Counter()
    for _, tokens in docs:
        for token in set(tokens):
            df[token] += 1
    k1, b = 1.5, 0.75
    scores: dict[str, float] = {}
    unique_query = list(dict.fromkeys(query_tokens))
    for doc_id, tokens in docs:
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for token in unique_query:
            freq = tf.get(token, 0)
            if freq == 0:
                continue
            idf = math.log((n_docs - df[token] + 0.5) / (df[token] + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
            score += idf * (freq * (k1 + 1.0)) / max(denom, 1e-9)
        scores[doc_id] = score
    return scores


def search_catalog(
    products: list[dict[str, Any]],
    preferences: list[dict[str, Any]],
    *,
    query: str = "",
    category: str | None = None,
    min_price: float | None = None,
    max_price: float | None = None,
    required_options: dict[str, str] | None = None,
    excluded_options: dict[str, str] | None = None,
    in_stock_only: bool = True,
    use_profile: bool = True,
    limit: int = 8,
) -> dict[str, Any]:
    """执行结构化过滤、词法召回与画像融合排序，零命中时提供可解释降级候选。

    规则遵循《用户画像约定》：
    1. 只有 use_profile=True、scope='long_term' 且 source='explicit' 的 avoid 才作硬过滤；
    2. 若当前 query 或 required_options 明确提出冲突需求，自动覆盖对应历史 avoid 并记录；
    3. prefer 与非 explicit 的 avoid 仅作为排序特征，通过 RRF 与需求相关度融合且权重更低；
    4. 严格筛选零命中时，按“放宽画像硬排斥 → 放宽预算/库存 → 宽泛关键词”顺序给出降级候选。

    Args:
        products: 业务库中的商品实体列表。
        preferences: 当前用户的结构化偏好列表（通常为长期偏好）。
        query: 自然语言或关键词检索词。
        category: 可选品类过滤。
        min_price: 最低价格限制。
        max_price: 最高预算限制。
        required_options: 必须满足的结构化规格条件。
        excluded_options: 本次明确排除的规格条件。
        in_stock_only: 是否只保留有货规格。
        use_profile: 是否启用用户画像参与过滤与排序。
        limit: 返回结果条数上限。

    Returns:
        含 total_matched、results、applied_profile、profile_overrides、
        excluded_by_profile_count、fallback_candidates 与 relaxation_notes 的结构化检索结果。
    """
    req_opts = {k: str(v) for k, v in (required_options or {}).items()}
    exc_opts = {k: str(v) for k, v in (excluded_options or {}).items()}
    query_clean = query.strip()
    query_tokens = _tokenize(query_clean)

    # 筛选与当前请求相关的长期画像，并检测是否被当前明确需求覆盖。
    active_prefs: list[dict[str, Any]] = []
    hard_avoid_prefs: list[dict[str, Any]] = []
    soft_prefs: list[dict[str, Any]] = []
    profile_overrides: list[dict[str, Any]] = []

    if use_profile:
        for pref in preferences:
            if pref.get("scope", "long_term") != "long_term":
                continue
            if category and not _category_matches(category, pref.get("category")):
                continue
            if pref.get("polarity") == "avoid" and pref.get("source") == "explicit":
                if _current_overrides_avoid(pref, query_clean, req_opts):
                    profile_overrides.append(
                        {
                            "category": pref["category"],
                            "attribute": pref["attribute"],
                            "value": pref["value"],
                            "reason": "当前明确需求优先于历史排斥偏好",
                        }
                    )
                    continue
                hard_avoid_prefs.append(pref)
                active_prefs.append(pref)
            else:
                soft_prefs.append(pref)
                active_prefs.append(pref)

    # 展平所有商品规格为候选条目。
    all_entries: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (product, variant)
        for product in products
        for variant in (product.get("variants") or {}).values()
    ]

    def _run_pipeline(
        *,
        apply_hard_avoid: bool,
        price_upper: float | None,
        require_stock: bool,
        require_query_hit: bool,
    ) -> tuple[list[dict[str, Any]], int]:
        filtered: list[tuple[dict[str, Any], dict[str, Any]]] = []
        excluded_by_profile = 0
        for product, variant in all_entries:
            name = str(product.get("name", ""))
            price = float(variant["price"])
            if not _category_matches(name, category):
                continue
            if require_stock and not variant.get("available"):
                continue
            if min_price is not None and price < float(min_price):
                continue
            if price_upper is not None and price > float(price_upper):
                continue
            if not _matches_option_constraints(variant.get("options") or {}, req_opts, exc_opts):
                continue
            if apply_hard_avoid and any(
                _variant_matches_preference(name, variant, pref) for pref in hard_avoid_prefs
            ):
                excluded_by_profile += 1
                continue
            filtered.append((product, variant))

        docs = [
            (str(variant["item_id"]), _tokenize(_variant_document(product, variant)))
            for product, variant in filtered
        ]
        bm25 = _bm25_scores(docs, query_tokens)

        scored: list[dict[str, Any]] = []
        for product, variant in filtered:
            item_id = str(variant["item_id"])
            name = str(product.get("name", ""))
            lexical = bm25.get(item_id, 0.0)
            # 当同时给出 query 与商品名称完全/子串命中时给予精确品类加分。
            if query_clean and (
                name.casefold() in query_clean.casefold()
                or query_clean.casefold() in name.casefold()
            ):
                lexical += 2.0
            if require_query_hit and query_tokens and lexical <= 0.0:
                continue

            matched_prefs: list[dict[str, Any]] = []
            profile_score = 0.0
            for pref in soft_prefs:
                if _variant_matches_preference(name, variant, pref):
                    weight = float(pref.get("confidence", 0.5))
                    if pref.get("source") == "explicit":
                        weight *= 1.25
                    sign = 1.0 if pref.get("polarity") == "prefer" else -1.0
                    profile_score += sign * weight
                    matched_prefs.append(
                        {
                            "category": pref["category"],
                            "attribute": pref["attribute"],
                            "value": pref["value"],
                            "polarity": pref["polarity"],
                            "source": pref["source"],
                            "evidence": pref["evidence"],
                        }
                    )
            scored.append(
                {
                    "product_id": product["product_id"],
                    "product_name": name,
                    "item_id": item_id,
                    "price": float(variant["price"]),
                    "available": bool(variant.get("available")),
                    "options": dict(variant.get("options") or {}),
                    "_demand": lexical,
                    "_profile": profile_score,
                    "matched_preferences": matched_prefs,
                }
            )

        if not scored:
            return [], excluded_by_profile

        # RRF 融合：同分并列名次，避免无查询或需求同分时价格次序压过画像偏好；
        # 当需求相关度有差异时，需求权重 1.0 始终高于画像权重 0.45。
        def _competition_ranks(rows: list[dict[str, Any]], key_name: str) -> dict[str, int]:
            ordered = sorted(rows, key=lambda x: -round(float(x[key_name]), 6))
            ranks: dict[str, int] = {}
            prev_val: float | None = None
            prev_rank = 1
            for idx, item in enumerate(ordered, 1):
                val = round(float(item[key_name]), 6)
                if prev_val is None or val != prev_val:
                    prev_rank = idx
                    prev_val = val
                ranks[item["item_id"]] = prev_rank
            return ranks

        demand_rank = _competition_ranks(scored, "_demand")
        profile_rank = _competition_ranks(scored, "_profile")
        has_demand_signal = any(row["_demand"] > 0.0 for row in scored)
        has_profile_signal = any(row["_profile"] != 0.0 for row in scored)
        rrf_k = 60.0
        for row in scored:
            d_rrf = (1.0 / (rrf_k + demand_rank[row["item_id"]])) if has_demand_signal else 0.0
            p_rrf = (0.45 / (rrf_k + profile_rank[row["item_id"]])) if has_profile_signal else 0.0
            row["score"] = round(d_rrf + p_rrf, 6)
        scored.sort(
            key=lambda x: (-x["score"], -x["_demand"], -x["_profile"], x["price"], x["item_id"])
        )
        cleaned = [{k: v for k, v in row.items() if not k.startswith("_")} for row in scored]
        return cleaned, excluded_by_profile

    matched, excluded_by_profile = _run_pipeline(
        apply_hard_avoid=True,
        price_upper=float(max_price) if max_price is not None else None,
        require_stock=in_stock_only,
        require_query_hit=bool(query_tokens),
    )

    fallback_candidates: list[dict[str, Any]] = []
    relaxation_notes: list[str] = []
    if not matched:
        if excluded_by_profile > 0:
            relaxed, _ = _run_pipeline(
                apply_hard_avoid=False,
                price_upper=float(max_price) if max_price is not None else None,
                require_stock=in_stock_only,
                require_query_hit=bool(query_tokens),
            )
            if relaxed:
                fallback_candidates = relaxed[: min(limit, 5)]
                relaxation_notes.append(
                    f"有 {excluded_by_profile} 个候选因命中历史明确排斥偏好被过滤；"
                    "以下为放宽画像排斥后的相近候选"
                )
        if not fallback_candidates and (max_price is not None or in_stock_only):
            wider_price = float(max_price) * 1.2 if max_price is not None else None
            relaxed, _ = _run_pipeline(
                apply_hard_avoid=True,
                price_upper=wider_price,
                require_stock=False,
                require_query_hit=bool(query_tokens),
            )
            if relaxed:
                fallback_candidates = relaxed[: min(limit, 5)]
                relaxation_notes.append(
                    "严格预算或有货条件下无匹配；以下为放宽预算（+20%）或包含缺货规格的参考候选"
                )
        if not fallback_candidates and category:
            relaxed, _ = _run_pipeline(
                apply_hard_avoid=False,
                price_upper=None,
                require_stock=False,
                require_query_hit=False,
            )
            if relaxed:
                fallback_candidates = relaxed[: min(limit, 5)]
                relaxation_notes.append(f"在品类“{category}”下放宽附加规格与预算后找到以下参考候选")

    applied_profile = [
        {
            "category": pref["category"],
            "attribute": pref["attribute"],
            "value": pref["value"],
            "polarity": pref["polarity"],
            "source": pref["source"],
            "evidence": pref["evidence"],
            "mode": "hard_filter" if pref in hard_avoid_prefs else "ranking",
        }
        for pref in active_prefs
    ]
    return {
        "total_matched": len(matched),
        "results": matched[:limit],
        "applied_profile": applied_profile,
        "profile_overrides": profile_overrides,
        "excluded_by_profile_count": excluded_by_profile,
        "fallback_candidates": fallback_candidates,
        "relaxation_notes": relaxation_notes,
    }
