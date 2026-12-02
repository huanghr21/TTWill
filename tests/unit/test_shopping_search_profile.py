"""验证导购商品检索、结构化用户画像过滤排序、冲突覆盖与降级逻辑。"""

from copy import deepcopy
from pathlib import Path

import pytest

from ttwill.backend import BusinessError, RetailBackend


@pytest.fixture
def shopping_backend(tmp_path: Path, seed_snapshot: dict) -> RetailBackend:
    """构造含耳机与 T 恤多规格（含缺货与不同属性）的独立业务库。"""
    snapshot = deepcopy(seed_snapshot)
    snapshot["products"]["p_hp"] = {
        "product_id": "p_hp",
        "name": "耳机",
        "variants": {
            "hp_in_black": {
                "item_id": "hp_in_black",
                "price": 599.0,
                "available": True,
                "options": {"type": "入耳式", "color": "黑色", "connectivity": "无线"},
            },
            "hp_over_black": {
                "item_id": "hp_over_black",
                "price": 899.0,
                "available": True,
                "options": {"type": "包耳式", "color": "黑色", "connectivity": "无线"},
            },
            "hp_over_blue": {
                "item_id": "hp_over_blue",
                "price": 799.0,
                "available": True,
                "options": {"type": "包耳式", "color": "蓝色", "connectivity": "无线"},
            },
            "hp_over_oos": {
                "item_id": "hp_over_oos",
                "price": 699.0,
                "available": False,
                "options": {"type": "包耳式", "color": "白色", "connectivity": "无线"},
            },
        },
    }
    snapshot["products"]["p_tshirt"] = {
        "product_id": "p_tshirt",
        "name": "T恤",
        "variants": {
            "ts_cotton_black": {
                "item_id": "ts_cotton_black",
                "price": 299.0,
                "available": True,
                "options": {"color": "黑色", "material": "棉", "size": "M", "style": "V领"},
            },
            "ts_poly_blue": {
                "item_id": "ts_poly_blue",
                "price": 249.0,
                "available": True,
                "options": {"color": "蓝色", "material": "聚酯纤维", "size": "M", "style": "圆领"},
            },
        },
    }
    backend = RetailBackend(tmp_path / "shopping.sqlite")
    backend.initialize(snapshot)
    yield backend
    backend.close()


def test_search_products_structured_filters_and_chinese_aliases(
    shopping_backend: RetailBackend,
) -> None:
    """支持中英文属性别名、价格上限与库存过滤。"""
    result = shopping_backend.query(
        "u1",
        "search_products",
        {
            "category": "耳机",
            "max_price": 850,
            "required_options": {"佩戴方式": "包耳式"},
            "in_stock_only": True,
        },
    )
    assert [row["item_id"] for row in result["results"]] == ["hp_over_blue"]
    assert result["total_matched"] == 1


def test_explicit_avoid_hard_filters_and_prefer_boosts_ranking(
    shopping_backend: RetailBackend,
) -> None:
    """明确表达的 avoid 作硬过滤，prefer 作排序加权并附来源依据。"""
    shopping_backend.upsert_preference(
        "u1",
        {
            "category": "耳机",
            "attribute": "佩戴方式",
            "value": "入耳式",
            "polarity": "avoid",
            "source": "explicit",
            "evidence": "用户说：入耳式戴着耳朵疼",
            "scope": "long_term",
        },
    )
    shopping_backend.upsert_preference(
        "u1",
        {
            "category": "*",
            "attribute": "颜色",
            "value": "黑色",
            "polarity": "prefer",
            "source": "explicit",
            "evidence": "用户说：平时一直偏爱黑色",
            "scope": "long_term",
        },
    )
    result = shopping_backend.query(
        "u1",
        "search_products",
        {"category": "耳机", "in_stock_only": True, "use_profile": True},
    )
    ids = [row["item_id"] for row in result["results"]]
    assert "hp_in_black" not in ids
    assert result["excluded_by_profile_count"] == 1
    assert ids[0] == "hp_over_black"
    assert any(
        pref["evidence"] == "用户说：平时一直偏爱黑色"
        for pref in result["results"][0]["matched_preferences"]
    )


def test_inferred_avoid_does_not_hard_filter(shopping_backend: RetailBackend) -> None:
    """行为推断的 avoid 不做硬过滤，仅在排序中降权。"""
    shopping_backend.upsert_preference(
        "u1",
        {
            "category": "耳机",
            "attribute": "type",
            "value": "入耳式",
            "polarity": "avoid",
            "source": "return",
            "evidence": "曾退过一次入耳式耳机",
            "scope": "long_term",
        },
    )
    result = shopping_backend.query(
        "u1",
        "search_products",
        {"category": "耳机", "in_stock_only": True, "use_profile": True},
    )
    ids = [row["item_id"] for row in result["results"]]
    assert "hp_in_black" in ids
    assert result["excluded_by_profile_count"] == 0
    assert ids[-1] == "hp_in_black"


def test_current_explicit_requirement_overrides_historical_avoid(
    shopping_backend: RetailBackend,
) -> None:
    """当前明确需求优先于历史排斥画像，并记录覆盖说明。"""
    shopping_backend.upsert_preference(
        "u1",
        {
            "category": "耳机",
            "attribute": "佩戴方式",
            "value": "入耳式",
            "polarity": "avoid",
            "source": "explicit",
            "evidence": "之前说不喜欢入耳式",
            "scope": "long_term",
        },
    )
    result = shopping_backend.query(
        "u1",
        "search_products",
        {"category": "耳机", "query": "入耳式 黑色", "use_profile": True},
    )
    assert result["results"][0]["item_id"] == "hp_in_black"
    assert len(result["profile_overrides"]) == 1
    assert result["profile_overrides"][0]["value"] == "入耳式"

    exact = shopping_backend.query(
        "u1",
        "search_products",
        {"category": "耳机", "required_options": {"佩戴方式": "入耳式"}, "use_profile": True},
    )
    assert [row["item_id"] for row in exact["results"]] == ["hp_in_black"]
    assert len(exact["profile_overrides"]) == 1


def test_gifting_use_profile_false_and_session_scope_isolation(
    shopping_backend: RetailBackend,
) -> None:
    """送礼场景 use_profile=False 忽略本人画像；session 条件不进入长期画像。"""
    shopping_backend.upsert_preference(
        "u1",
        {
            "category": "耳机",
            "attribute": "佩戴方式",
            "value": "入耳式",
            "polarity": "avoid",
            "source": "explicit",
            "evidence": "本人不戴入耳式",
            "scope": "long_term",
        },
    )
    shopping_backend.upsert_preference(
        "u1",
        {
            "category": "T恤",
            "attribute": "颜色",
            "value": "蓝色",
            "polarity": "prefer",
            "source": "explicit",
            "evidence": "给父亲买的蓝色T恤",
            "scope": "session",
        },
    )
    long_term = shopping_backend.query("u1", "get_user_profile", {"include_session": False})
    assert len(long_term["preferences"]) == 1
    assert long_term["preferences"][0]["category"] == "耳机"

    gift_search = shopping_backend.query(
        "u1",
        "search_products",
        {"category": "耳机", "use_profile": False},
    )
    assert "hp_in_black" in [row["item_id"] for row in gift_search["results"]]


def test_preference_conflict_resolution_and_removal(shopping_backend: RetailBackend) -> None:
    """推断偏好不能覆盖明确偏好；用户修正后可删除旧偏好。"""
    created = shopping_backend.upsert_preference(
        "u1",
        {
            "category": "耳机",
            "attribute": "type",
            "value": "入耳式",
            "polarity": "avoid",
            "source": "explicit",
            "evidence": "不喜欢入耳式",
            "scope": "long_term",
        },
    )
    assert created["status"] == "created"
    kept = shopping_backend.upsert_preference(
        "u1",
        {
            "category": "耳机",
            "attribute": "type",
            "value": "入耳式",
            "polarity": "prefer",
            "source": "browse",
            "evidence": "浏览了一次入耳式",
            "scope": "long_term",
        },
    )
    assert kept["status"] == "kept_explicit"
    assert kept["preference"]["polarity"] == "avoid"

    removed = shopping_backend.upsert_preference(
        "u1",
        {
            "category": "耳机",
            "attribute": "佩戴方式",
            "value": "入耳式",
            "evidence": "用户说现在不介意入耳式了",
            "remove": True,
        },
    )
    assert removed["status"] == "removed" and removed["removed_count"] == 1
    profile = shopping_backend.query("u1", "get_user_profile", {})
    assert profile["preferences"] == []


def test_zero_hit_fallback_relaxation(shopping_backend: RetailBackend) -> None:
    """严格条件零命中时返回可解释的降级候选。"""
    result = shopping_backend.query(
        "u1",
        "search_products",
        {"category": "耳机", "max_price": 500, "in_stock_only": True},
    )
    assert result["total_matched"] == 0
    assert result["results"] == []
    assert result["fallback_candidates"]
    assert result["relaxation_notes"]


def test_export_snapshot_excludes_user_preferences(shopping_backend: RetailBackend) -> None:
    """user_preferences 表不影响导出给 τ² 判分的业务快照结构。"""
    shopping_backend.upsert_preference(
        "u1",
        {
            "category": "*",
            "attribute": "color",
            "value": "黑色",
            "polarity": "prefer",
            "source": "explicit",
            "evidence": "偏爱黑色",
            "scope": "long_term",
        },
    )
    snapshot = shopping_backend.export_snapshot()
    assert set(snapshot) == {"users", "products", "orders"}


def test_stainless_steel_preference_does_not_match_glass_or_plastic(
    tmp_path: Path, seed_snapshot: dict
) -> None:
    """“不锈钢”作为材质名词不得被误判为否定前缀而错误匹配玻璃或塑料。"""
    snapshot = deepcopy(seed_snapshot)
    snapshot["products"]["p_cup"] = {
        "product_id": "p_cup",
        "name": "水杯",
        "variants": {
            "cup_glass": {
                "item_id": "cup_glass",
                "price": 315.0,
                "available": True,
                "options": {"color": "黑色", "material": "玻璃", "capacity": "500毫升"},
            },
            "cup_steel": {
                "item_id": "cup_steel",
                "price": 369.0,
                "available": True,
                "options": {"color": "黑色", "material": "不锈钢", "capacity": "500毫升"},
            },
        },
    }
    backend = RetailBackend(tmp_path / "cup.sqlite")
    try:
        backend.initialize(snapshot)
        backend.upsert_preference(
            "u1",
            {
                "category": "水杯",
                "attribute": "材质",
                "value": "不锈钢",
                "polarity": "prefer",
                "source": "explicit",
                "evidence": "偏爱不锈钢水杯",
                "scope": "long_term",
            },
        )
        res = backend.query("u1", "search_products", {"category": "水杯", "use_profile": True})
        assert [r["item_id"] for r in res["results"]] == ["cup_steel", "cup_glass"]
        assert len(res["results"][0]["matched_preferences"]) == 1
        assert res["results"][1]["matched_preferences"] == []
    finally:
        backend.close()


def test_deliver_order_helper_transitions_pending_to_delivered(
    shopping_backend: RetailBackend,
) -> None:
    """演示辅助方法可将待发货订单推进为已送达，并拒绝已取消订单。"""
    delivered = shopping_backend.deliver_order("#W0000001")
    assert delivered["status"] == "delivered"
    assert delivered["fulfillments"]
    with pytest.raises(BusinessError) as err:
        shopping_backend.deliver_order("#W0000001")
    assert err.value.code == "invalid_status"
