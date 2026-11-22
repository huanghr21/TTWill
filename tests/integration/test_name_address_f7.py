"""F7 姓名与地址入口校验离线回归测试。"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ttwill.backend import BusinessError, RetailBackend
from ttwill.backend.arguments import AddressArguments, NameZipArguments
from ttwill.core.coordinator import ConversationState, Coordinator
from ttwill.gateway import CallContext, SessionContext, ToolGateway
from ttwill.gateway.skills import SkillCatalog
from ttwill.tracing import Trace


def _seed_snapshot() -> dict:
    """构造含中文姓名与标准地址拆分的最小测试业务快照。"""
    return {
        "users": {
            "jing_wu_3865": {
                "user_id": "jing_wu_3865",
                "name": {"first_name": "静", "last_name": "吴"},
                "address": {
                    "address1": "中山路224号",
                    "address2": "491室",
                    "city": "北京市",
                    "country": "中国",
                    "state": "北京市",
                    "zip": "100020",
                },
                "email": "jing.wu@example.com",
                "payment_methods": {},
                "orders": ["#W1845024"],
            }
        },
        "orders": {
            "#W1845024": {
                "order_id": "#W1845024",
                "user_id": "jing_wu_3865",
                "address": {
                    "address1": "人民路517号",
                    "address2": "183室",
                    "city": "大连市",
                    "country": "中国",
                    "state": "辽宁省",
                    "zip": "116001",
                },
                "items": [
                    {
                        "name": "办公椅",
                        "product_id": "1001",
                        "item_id": "2001",
                        "price": 100.0,
                        "options": {},
                    }
                ],
                "fulfillments": [],
                "status": "pending",
                "payment_history": [],
            }
        },
        "products": {
            "1001": {
                "name": "办公椅",
                "product_id": "1001",
                "variants": {
                    "2001": {"item_id": "2001", "options": {}, "available": True, "price": 100.0}
                },
            }
        },
    }


def _make_gateway(tmp_path: Path, skill_catalog: SkillCatalog) -> tuple[RetailBackend, ToolGateway]:
    """初始化独立业务库与工具网关。"""
    backend = RetailBackend(tmp_path / "business.sqlite")
    backend.initialize(_seed_snapshot())
    trace = Trace(tmp_path / "trace.jsonl", "session-f7")
    gateway = ToolGateway(backend, trace, skill_catalog)
    return backend, gateway


def _verified_order_context(gateway: ToolGateway, tool_name: str) -> CallContext:
    """完成身份验证并为订单服务实例加载目标动作对应的 Skill。"""
    session = SessionContext("session-f7")
    coord = CallContext(session, "coordinator", "coord-1")
    user_id = gateway.call(
        coord,
        "find_user_id_by_name_zip",
        {"first_name": "静", "last_name": "吴", "zip": "100020"},
    )
    assert user_id == "jing_wu_3865"
    worker = CallContext(session, "order_service", "worker-1", task_id="task-addr", revision=1)
    gateway.call(worker, "load_skill", {"name": gateway.skills.required_skill(tool_name)})
    return worker


@pytest.mark.parametrize(
    ("first_name", "last_name", "expected_snippet"),
    [
        ("吴静", "吴静", "不能相同"),
        ("吴静", "吴", "不能以 last_name（姓）开头"),
    ],
)
def test_name_format_errors_rejected_without_querying_backend(
    tmp_path: Path,
    skill_catalog: SkillCatalog,
    first_name: str,
    last_name: str,
    expected_snippet: str,
) -> None:
    """两栏相同或全名填进名时在入口直接拒绝，返回拆法且不查库。"""
    backend, gateway = _make_gateway(tmp_path, skill_catalog)
    spy = MagicMock(side_effect=backend.find_user_id_by_name_zip)
    backend.find_user_id_by_name_zip = spy  # type: ignore[method-assign]
    context = CallContext(SessionContext("session-f7"), "coordinator", "coord-1")

    with pytest.raises(BusinessError) as exc_info:
        gateway.call(
            context,
            "find_user_id_by_name_zip",
            {"first_name": first_name, "last_name": last_name, "zip": "100020"},
        )

    assert exc_info.value.code == "invalid_name_format"
    assert expected_snippet in str(exc_info.value)
    assert "last_name='吴'、first_name='静'" in str(exc_info.value)
    spy.assert_not_called()
    assert context.session.user_id is None


def test_name_lookup_not_found_hints_swap_without_auto_swapping(
    tmp_path: Path, skill_catalog: SkillCatalog
) -> None:
    """姓、名填反导致查不到时提示核对是否拆反，不由代码自动互换重查。"""
    _, gateway = _make_gateway(tmp_path, skill_catalog)
    context = CallContext(SessionContext("session-f7"), "coordinator", "coord-1")

    with pytest.raises(BusinessError) as exc_info:
        gateway.call(
            context,
            "find_user_id_by_name_zip",
            {"first_name": "吴", "last_name": "静", "zip": "100020"},
        )

    assert exc_info.value.code == "identity_not_unique"
    assert "核对姓、名是否拆反" in str(exc_info.value)
    assert context.session.user_id is None

    user_id = gateway.call(
        context,
        "find_user_id_by_name_zip",
        {"first_name": "静", "last_name": "吴", "zip": "100020"},
    )
    assert user_id == "jing_wu_3865"


@pytest.mark.parametrize("tool_name", ["modify_pending_order_address", "modify_user_address"])
@pytest.mark.parametrize(
    ("bad_fields", "expected_snippet"),
    [
        (
            {"address1": "北京市建国门外大街144号", "address2": "925室"},
            "不得包含城市或省份",
        ),
        (
            {
                "address1": "辽宁省青年大街943号",
                "address2": "356室",
                "city": "沈阳市",
                "state": "辽宁省",
            },
            "不得包含城市或省份",
        ),
        (
            {"address1": "青年大街943号356室", "address2": ""},
            "address2 为空",
        ),
        (
            {"address1": "中山路224号2栋", "address2": ""},
            "address2 为空",
        ),
        (
            {"address1": "中山路224号3单元", "address2": ""},
            "address2 为空",
        ),
    ],
)
def test_address_format_errors_rejected_on_both_write_tools(
    tmp_path: Path,
    skill_catalog: SkillCatalog,
    tool_name: str,
    bad_fields: dict,
    expected_snippet: str,
) -> None:
    """改订单地址和改默认地址均拦截省市并入或房号并入且 address2 为空。"""
    _, gateway = _make_gateway(tmp_path, skill_catalog)
    worker = _verified_order_context(gateway, tool_name)
    args = {
        "address1": "建国门外大街144号",
        "address2": "925室",
        "city": "北京市",
        "state": "北京市",
        "country": "中国",
        "zip": "100028",
        **bad_fields,
    }
    if tool_name == "modify_pending_order_address":
        args["order_id"] = "#W1845024"
    else:
        args["user_id"] = "jing_wu_3865"

    with pytest.raises(BusinessError) as exc_info:
        gateway.call(worker, tool_name, args)

    assert exc_info.value.code == "invalid_address_format"
    assert expected_snippet in str(exc_info.value)
    assert "中山路224号" in str(exc_info.value)


@pytest.mark.parametrize("tool_name", ["modify_pending_order_address", "modify_user_address"])
def test_street_name_containing_city_prefix_is_not_false_positive_and_commits(
    tmp_path: Path, skill_catalog: SkillCatalog, tool_name: str
) -> None:
    """“北京路100号”这类街道名不被误拦，正确地址在两条路径均可准备并提交。"""
    backend, gateway = _make_gateway(tmp_path, skill_catalog)
    worker = _verified_order_context(gateway, tool_name)
    args = {
        "address1": "北京路100号",
        "address2": "",
        "city": "北京市",
        "state": "北京市",
        "country": "中国",
        "zip": "100028",
    }
    if tool_name == "modify_pending_order_address":
        args["order_id"] = "#W1845024"
    else:
        args["user_id"] = "jing_wu_3865"

    prepared = gateway.call(worker, tool_name, args)
    assert prepared["status"] == "prepared"

    coord = CallContext(worker.session, "coordinator", "coord-1")
    committed = gateway.commit(coord, prepared["operation_id"], prepared["args"])
    assert committed["status"] == "committed"

    snapshot = backend.export_snapshot()
    if tool_name == "modify_pending_order_address":
        assert snapshot["orders"]["#W1845024"]["address"]["address1"] == "北京路100号"
    else:
        assert snapshot["users"]["jing_wu_3865"]["address"]["address1"] == "北京路100号"


def test_argument_schemas_and_coordinator_prompt_contain_f7_examples(
    tmp_path: Path, skill_catalog: SkillCatalog
) -> None:
    """姓名与地址参数说明含正反例，协调者提示含复制地址逐字段照抄说明。"""
    name_props = NameZipArguments.model_json_schema()["properties"]
    assert "吴静" in name_props["first_name"]["description"]
    assert "反例" in name_props["first_name"]["description"]
    assert "复姓" in name_props["last_name"]["description"]

    addr_props = AddressArguments.model_json_schema()["properties"]
    assert "中山路224号" in addr_props["address1"]["description"]
    assert "491室" in addr_props["address2"]["description"]
    assert "北京市" in addr_props["city"]["description"]
    assert "北京市" in addr_props["state"]["description"]

    _, gateway = _make_gateway(tmp_path, skill_catalog)
    runner = MagicMock()
    runner.registry.catalog.return_value = []
    coordinator = Coordinator(
        gateway=gateway,
        runner=runner,
        llm=MagicMock(),
        max_rounds=8,
        judge=MagicMock(),
    )
    messages = coordinator._messages(ConversationState(SessionContext("session-f7")))
    system_prompt = messages[0]["content"]
    assert "复制已有订单或账户的地址时" in system_prompt
    assert "逐字段照抄" in system_prompt
