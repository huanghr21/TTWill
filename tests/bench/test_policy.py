"""验证固定零售政策的原文拆分、三项精确排除及分层接入。"""

from pathlib import Path

import pytest

from ttwill.bench.policy import extract_policy
from ttwill.bench.retail import load_retail_bundle
from ttwill.gateway.skills import SkillCatalog

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def policy() -> str:
    """读取已校验哈希的真实中文包政策，不导入 τ² 运行依赖。"""
    return load_retail_bundle(ROOT / "data" / "source").policy


def test_every_heading_starts_an_exact_nonoverlapping_section(policy: str) -> None:
    """任意级标题均单独索引，按顺序拼接可逐字节还原原政策。"""
    sections, _ = extract_policy(policy)
    assert list(sections) == [
        "Retail agent policy",
        "Domain basic",
        "User",
        "Product",
        "Order",
        "Generic action rules",
        "Cancel pending order",
        "Modify pending order",
        "Modify payment",
        "Modify items",
        "Return delivered order",
        "Exchange delivered order",
    ]
    assert "".join(sections.values()).encode() == policy.encode()
    assert sections["Modify pending order"].startswith("## Modify pending order\n")
    assert "### Modify payment" not in sections["Modify pending order"]
    assert sections["Modify payment"].startswith("### Modify payment\n")


def test_exclusion_covers_protocol_and_code_confirmation_rules(policy: str) -> None:
    """三项清单分别覆盖完整工具协议与代码承担的通用确认条款。"""
    sections, exclusions = extract_policy(policy)
    assert [item["id"] for item in exclusions] == [
        "tau2.single_tool_call",
        "tau2.no_simultaneous_response",
        "ttwill.code_confirmation",
    ]
    paragraph = next(paragraph for paragraph in policy.split("\n\n") if "at most" in paragraph)
    assert "".join(item["text"] for item in exclusions[:2]) == paragraph
    confirmation = (
        "Before taking any action that updates the database (cancel, modify, return, exchange), "
        "you must list the action details and obtain explicit user confirmation (yes) to proceed."
    )
    assert exclusions[2]["text"] == confirmation
    assert all(set(item) == {"id", "text", "reason"} for item in exclusions)
    catalog = SkillCatalog(ROOT / "skills", sections, exclusions)
    original_general = sections["Retail agent policy"]
    assert (
        original_general.replace(paragraph, "").replace(confirmation, "") in catalog.common_policy
    )
    assert "If you respond to the user" not in catalog.common_policy
    assert "explicit user confirmation" not in catalog.common_policy
    assert "only help one user per conversation" in catalog.common_policy


def test_common_and_loaded_policy_preserve_every_applicable_character(policy: str) -> None:
    """协调者完整政策与子 Agent 分层政策均逐字保留三项排除之外的内容。"""
    sections, exclusions = extract_policy(policy)
    catalog = SkillCatalog(ROOT / "skills", sections, exclusions)
    referenced = set()
    for capability in ("order_service", "after_sales"):
        for name in catalog.names(capability):
            loaded = catalog.load(capability, name)
            expected = "".join(sections[section] for section in loaded["policy_sections"])
            assert loaded["content"].startswith(expected)
            assert loaded["content"][len(expected) :].lstrip("\n").startswith("## 操作要点")
            referenced.update(loaded["policy_sections"])
    expected_common = "".join(text for name, text in sections.items() if name not in referenced)
    expected_filtered = policy
    for exclusion in exclusions:
        expected_common = expected_common.replace(exclusion["text"], "")
        expected_filtered = expected_filtered.replace(exclusion["text"], "")
    assert catalog.full_policy.encode() == expected_filtered.encode()
    assert catalog.common_policy.encode() == expected_common.encode()
    assert len(expected_filtered) == len(expected_common) + sum(
        len(sections[name]) for name in referenced
    )
    assert sections["Generic action rules"] in catalog.common_policy
    assert sections["User"] in catalog.common_policy
    assert sections["Modify items"] not in catalog.common_policy


@pytest.mark.parametrize(
    "name",
    [
        "Cancel pending order",
        "Modify pending order",
        "Modify payment",
        "Modify items",
        "Return delivered order",
        "Exchange delivered order",
    ],
)
def test_action_confirmation_and_business_rules_remain_verbatim(policy: str, name: str) -> None:
    """动作章节的核对信息与确认后结果原文保留，并常驻协调者的完整政策。"""
    sections, exclusions = extract_policy(policy)
    catalog = SkillCatalog(ROOT / "skills", sections, exclusions)
    assert sections[name] in catalog.full_policy
    assert sections[name] not in catalog.common_policy
    assert "After user confirmation" in catalog.full_policy
    assert "The user needs to confirm the order id and the list of items to be returned." in (
        catalog.full_policy
    )


def test_policy_extraction_preserves_prefix_and_line_endings(policy: str) -> None:
    """标题前导内容与 CRLF 均保留，索引不标准化政策原文。"""
    original = "前导说明\r\n" + policy.replace("\n", "\r\n")
    sections, _ = extract_policy(original)
    assert sections[""] == "前导说明\r\n"
    assert "".join(sections.values()) == original


@pytest.mark.parametrize(
    "original",
    [
        "at most make one tool call",
        "If you respond to the user",
        "obtain explicit user confirmation (yes)",
    ],
)
def test_changed_exclusion_text_is_reported(policy: str, original: str) -> None:
    """三项排除任一措辞改变都必须显式报错，不能留下冲突条款。"""
    with pytest.raises(ValueError, match="固定来源不一致"):
        extract_policy(policy.replace(original, "已变化的来源条款"))


def test_duplicate_section_name_is_reported(policy: str) -> None:
    """标题重复时显式报错，避免字典覆盖导致业务政策丢失。"""
    with pytest.raises(ValueError, match="政策标题重复"):
        extract_policy(policy + "\n## Modify items\n新增文字。\n")
