"""使用 FastAPI TestClient 与 FakeModel 离线验证实时演示 Web 服务的全部接口。"""

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi.testclient import TestClient

from ttwill.llm import FakeModel
from ttwill.web import create_app


def _tool_msg(name: str, args: dict, call_id: str) -> dict:
    """构造单工具调用的假模型响应。"""
    return {
        "model": "fake",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 8},
    }


def test_web_demo_api_end_to_end(tmp_path: Path, seed_snapshot: dict) -> None:
    """验证首页、预设买家、模拟登录、画像增删、商品检索、对话回复、模拟签收与重置。"""
    config_path = Path("config.toml").resolve()
    responses = [
        _tool_msg("search_products", {"query": "蓝"}, "c1"),
        _tool_msg(
            "reply", {"message": "为您查到蓝色款商品（规格 a，¥20.00），需要帮您下单吗？"}, "c2"
        ),
    ]

    @asynccontextmanager
    async def fake_model_factory(_env_path: Path):
        """提供离线假模型上下文，不访问外部模型服务。"""
        yield FakeModel(responses)

    app = create_app(
        config_path,
        demo_dir=tmp_path / "web-demo",
        model_factory=fake_model_factory,
        seed_snapshot=seed_snapshot,
    )
    with TestClient(app) as client:
        # 1. 健康检查与首页 HTML。
        assert client.get("/api/health").json() == {"status": "ok"}
        home = client.get("/")
        assert home.status_code == 200
        assert "TTWill" in home.text

        # 2. 预设买家（含城市与分群下拉筛选）与匿名商品浏览。
        users_resp = client.get("/api/demo/users")
        assert users_resp.status_code == 200
        users_payload = users_resp.json()
        users_list = users_payload["users"]
        assert any(u["email"] == "u1@example.com" for u in users_list)
        assert "上海" in users_payload["cities"]
        rich_resp = client.get("/api/demo/users?segment=rich&city=上海")
        assert rich_resp.status_code == 200
        assert any(u["user_id"] == "u1" for u in rich_resp.json()["users"])

        prods_resp = client.get("/api/products")
        assert prods_resp.status_code == 200
        assert prods_resp.json()["total_matched"] >= 1

        # 3. 模拟登录买家。
        open_resp = client.post("/api/session/open", json={"email": "u1@example.com"})
        assert open_resp.status_code == 200
        session_data = open_resp.json()
        session_id = session_data["session_id"]
        assert session_data["user"]["user_id"] == "u1"
        assert len(session_data["orders"]) == len(seed_snapshot["users"]["u1"]["orders"])

        # 4. 注入示例画像 + 手动增删偏好。
        seed_resp = client.post(f"/api/session/{session_id}/profile/seed")
        assert seed_resp.status_code == 200
        assert len(seed_resp.json()["profile"]["preferences"]) == 3

        add_resp = client.post(
            f"/api/session/{session_id}/profile",
            json={
                "category": "T恤",
                "attribute": "颜色",
                "value": "绿色",
                "polarity": "avoid",
                "evidence": "测试手动添加",
            },
        )
        assert add_resp.status_code == 200
        assert len(add_resp.json()["profile"]["preferences"]) == 4

        del_resp = client.post(
            f"/api/session/{session_id}/profile",
            json={
                "category": "T恤",
                "attribute": "颜色",
                "value": "绿色",
                "evidence": "测试删除",
                "remove": True,
            },
        )
        assert del_resp.status_code == 200
        assert len(del_resp.json()["profile"]["preferences"]) == 3

        # 5. 发送对话消息，检查回复与观测轨迹。
        chat_resp = client.post(
            "/api/chat",
            json={"session_id": session_id, "message": "帮我找一下蓝色款商品"},
        )
        assert chat_resp.status_code == 200
        chat_data = chat_resp.json()
        assert "蓝色款" in chat_data["messages"][-1]["content"]
        assert any(ev["name"] == "search_products" for ev in chat_data["events"])
        assert chat_data["usage"]["calls"] >= 1

        # 6. 一键模拟发货签收（pending -> delivered）。
        deliver_resp = client.post(f"/api/demo/orders/W0000001/deliver?session_id={session_id}")
        assert deliver_resp.status_code == 200
        assert deliver_resp.json()["order"]["status"] == "delivered"

        # 7. 重置演示库后旧会话失效且订单恢复 pending。
        reset_resp = client.post("/api/demo/reset")
        assert reset_resp.status_code == 200
        assert client.get(f"/api/session/{session_id}/state").status_code == 404
        reopen = client.post("/api/session/open", json={"email": "u1@example.com"}).json()
        reopened_order = next(o for o in reopen["orders"] if o["order_id"] == "#W0000001")
        assert reopened_order["status"] == "pending"
