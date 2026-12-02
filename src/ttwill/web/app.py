"""提供买家模拟登录、商品/画像/订单侧栏、实时对话与 Agent 观测面板的 FastAPI 服务。"""

import asyncio
import json
from collections.abc import Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ttwill.agents.retail import build_registry
from ttwill.backend import BusinessError, RetailBackend
from ttwill.bench.retail import load_retail_bundle
from ttwill.bootstrap import load_skills
from ttwill.config import AppConfig, load_config
from ttwill.core.context import ContextCompiler
from ttwill.core.coordinator import Coordinator
from ttwill.core.runtime import PersistentRuntime
from ttwill.core.subagent import SubAgentRunner
from ttwill.gateway import ToolGateway
from ttwill.llm import CompatibleModel, LLMClient
from ttwill.persistence import Archive
from ttwill.persistence.checkpoints import open_checkpointer
from ttwill.tracing import Trace

STATIC_DIR = Path(__file__).resolve().parent / "static"

# 面向现场演示挑选的典型买家，涵盖待发货/已送达订单与礼品卡/信用卡组合。
PRESET_USER_IDS = (
    "haoran_wang_6181",
    "xinyi_chen_3271",
    "yuting_zhang_1902",
    "junjie_liu_6635",
    "yuting_li_8961",
)

DEMO_PROFILE_PRESET: list[dict[str, Any]] = [
    {
        "category": "耳机",
        "attribute": "佩戴方式",
        "value": "入耳式",
        "polarity": "avoid",
        "source": "explicit",
        "evidence": "演示预设：入耳式戴久了耳朵疼",
        "scope": "long_term",
    },
    {
        "category": "水杯",
        "attribute": "材质",
        "value": "不锈钢",
        "polarity": "prefer",
        "source": "explicit",
        "evidence": "演示预设：偏好耐摔保温的不锈钢水杯",
        "scope": "long_term",
    },
    {
        "category": "*",
        "attribute": "颜色",
        "value": "黑色",
        "polarity": "prefer",
        "source": "explicit",
        "evidence": "演示预设：日常数码与配件偏爱黑色",
        "scope": "long_term",
    },
]


class OpenSessionRequest(BaseModel):
    """打开或切换演示会话的请求体。"""

    email: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    zip: str | None = None
    thread_id: str | None = None


class ChatRequest(BaseModel):
    """发送一条买家对话消息的请求体。"""

    session_id: str = Field(min_length=1)
    message: str = Field(min_length=1)


class UpsertProfileRequest(BaseModel):
    """从左侧画像面板手动增删偏好记录的请求体。"""

    category: str = Field(min_length=1)
    attribute: str = Field(min_length=1)
    value: str = Field(min_length=1)
    polarity: str = "prefer"
    source: str = "explicit"
    evidence: str = "用户通过演示面板维护"
    scope: str = "long_term"
    remove: bool = False


@dataclass
class ActiveDemoSession:
    """保存一个活跃演示会话的运行时对象、轨迹与互斥锁。"""

    session_id: str
    thread_id: str
    user_id: str
    runtime: PersistentRuntime
    gateway: ToolGateway
    trace: Trace
    archive: Archive
    stack: AsyncExitStack
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    messages: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    last_confirmation_results: list[dict[str, Any]] = field(default_factory=list)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """读取 JSONL 文件，不存在时返回空列表。"""
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _usage_summary(usage_path: Path, session_id: str) -> dict[str, Any]:
    """统计指定会话的累计与最近一轮用量及 KV Cache 命中率。"""
    rows = [row for row in _read_jsonl(usage_path) if row.get("session_id") == session_id]
    in_tok = sum(int(r.get("input_tokens") or 0) for r in rows)
    cached_tok = sum(int(r.get("cached_input_tokens") or 0) for r in rows)
    out_tok = sum(int(r.get("output_tokens") or 0) for r in rows)
    cost = round(sum(float(r.get("cost") or 0.0) for r in rows), 5)
    hit_rate = round(cached_tok / in_tok, 4) if in_tok > 0 else 0.0
    return {
        "calls": len(rows),
        "input_tokens": in_tok,
        "cached_input_tokens": cached_tok,
        "uncached_input_tokens": max(0, in_tok - cached_tok),
        "output_tokens": out_tok,
        "cache_hit_rate": hit_rate,
        "cost_cny": cost,
    }


def _collect_turn_events(trace_path: Path, start_line: int) -> tuple[list[dict[str, Any]], int]:
    """从会话 JSONL 轨迹中增量提取本轮可读的观测事件。"""
    lines = _read_jsonl(trace_path)
    new_lines = lines[start_line:]
    events: list[dict[str, Any]] = []
    for item in new_lines:
        if item.get("event") != "end":
            continue
        kind = item.get("kind")
        if kind not in {"tool", "guard", "confirmation", "verification", "subagent", "handoff"}:
            continue
        attrs = item.get("attrs") or {}
        events.append(
            {
                "kind": kind,
                "name": item.get("name"),
                "status": item.get("status"),
                "duration_ms": round(float(item.get("duration_ms") or 0.0), 1),
                "capability": attrs.get("capability"),
                "reason": attrs.get("reason"),
                "allowed": attrs.get("allowed"),
                "operation_id": attrs.get("operation_id"),
                "decisions": attrs.get("decisions"),
            }
        )
    return events, len(lines)


class DemoManager:
    """管理演示业务库、种子数据、活跃对话运行时与安全生命周期清理。"""

    def __init__(
        self,
        config: AppConfig,
        demo_dir: Path,
        *,
        model_factory: Callable[[Path], Any] | None = None,
        seed_snapshot: dict[str, Any] | None = None,
    ) -> None:
        """初始化演示目录、业务后端与 Skill 资源。

        Args:
            config: 应用运行配置。
            demo_dir: 保存演示业务库、检查点、对话档案与轨迹的目录。
            model_factory: 可选模型工厂，测试时可注入 FakeModel 上下文管理器。
            seed_snapshot: 可选自定义种子数据；省略时从 data/source 加载中文零售库。
        """
        self.config = config
        self.demo_dir = Path(demo_dir).resolve()
        self.demo_dir.mkdir(parents=True, exist_ok=True)
        self.model_factory = model_factory or CompatibleModel
        self._seed = seed_snapshot
        self.skills = load_skills(config.root)
        self.db_path = self.demo_dir / "business.sqlite"
        self.checkpoint_path = self.demo_dir / "checkpoints.sqlite"
        self.archive_path = self.demo_dir / "archive.sqlite"
        self.backend = RetailBackend(self.db_path, ttl_seconds=config.backend.operation_ttl_seconds)
        self._ensure_initialized()
        self.sessions: dict[str, ActiveDemoSession] = {}
        self._trace_cursors: dict[str, int] = {}

    def _load_seed(self) -> dict[str, Any]:
        """按需加载并缓存中文零售种子数据。"""
        if self._seed is None:
            self._seed = load_retail_bundle(self.config.root / "data" / "source").database
        return self._seed

    def _ensure_initialized(self) -> None:
        """若业务库为空则自动导入初始中文业务快照。"""
        snap = self.backend.export_snapshot()
        if not snap["users"]:
            self.backend.initialize(self._load_seed())

    async def close_all(self) -> None:
        """关闭所有活跃会话的运行时连接并释放业务库。"""
        for session_id in list(self.sessions):
            await self.close_session(session_id)
        self.backend.close()

    async def close_session(self, session_id: str) -> None:
        """关闭单个演示会话并清理其异步资源栈。"""
        active = self.sessions.pop(session_id, None)
        self._trace_cursors.pop(session_id, None)
        if active is not None:
            await active.stack.aclose()

    async def reset_demo(self) -> dict[str, Any]:
        """关闭全部会话，重置演示数据库与检查点回到初始状态。"""
        for session_id in list(self.sessions):
            await self.close_session(session_id)
        self.backend.close()
        for path in (self.db_path, self.checkpoint_path, self.archive_path):
            if path.exists():
                path.unlink()
        self.backend = RetailBackend(
            self.db_path, ttl_seconds=self.config.backend.operation_ttl_seconds
        )
        self.backend.initialize(self._load_seed())
        return {"status": "reset", "demo_dir": str(self.demo_dir)}

    def preset_users(
        self,
        *,
        query: str = "",
        city: str | None = None,
        segment: str = "all",
        limit: int = 40,
    ) -> dict[str, Any]:
        """返回供前端按条件筛选与下拉选择的买家列表，同时提供城市选项列表。

        Args:
            query: 可选搜索关键词，匹配姓名、邮箱、城市或用户 ID。
            city: 可选城市精确过滤。
            segment: 账户特征筛选，可选 all / rich（待发与已达兼有）/
                pending / delivered / gift_card。
            limit: 最多返回的买家条数（1～100）。

        Returns:
            包含 total_users、matched_users、cities 与 users 列表的字典。
        """
        snap = self.backend.export_snapshot()
        users_map = snap["users"]
        orders_map = snap["orders"]
        q = query.strip().casefold()
        city_filter = city.strip() if city else ""
        preset_rank = {uid: idx for idx, uid in enumerate(PRESET_USER_IDS)}
        all_cities = sorted({u["address"]["city"] for u in users_map.values()})

        candidates: list[tuple[tuple[int, int, int, int, str], dict[str, Any]]] = []
        for uid, user in users_map.items():
            full_name = f"{user['name']['last_name']}{user['name']['first_name']}"
            email = user["email"]
            user_city = user["address"]["city"]
            if city_filter and user_city != city_filter:
                continue
            if q and not any(q in field.casefold() for field in (full_name, email, user_city, uid)):
                continue
            user_orders = [orders_map[oid] for oid in user.get("orders", []) if oid in orders_map]
            pending_cnt = sum(1 for o in user_orders if o["status"] == "pending")
            delivered_cnt = sum(1 for o in user_orders if o["status"] == "delivered")
            gift_balance = sum(
                float(pm.get("balance") or 0.0)
                for pm in (user.get("payment_methods") or {}).values()
                if pm.get("source") == "gift_card"
            )
            if segment == "rich" and not (pending_cnt > 0 and delivered_cnt > 0):
                continue
            if segment == "pending" and pending_cnt == 0:
                continue
            if segment == "delivered" and delivered_cnt == 0:
                continue
            if segment == "gift_card" and gift_balance <= 0:
                continue
            sort_key = (
                0 if uid in preset_rank else 1,
                preset_rank.get(uid, 9999),
                -(int(pending_cnt > 0) + int(delivered_cnt > 0) + int(gift_balance > 0)),
                -len(user_orders),
                uid,
            )
            candidates.append(
                (
                    sort_key,
                    {
                        "user_id": uid,
                        "full_name": full_name,
                        "email": email,
                        "zip": user["address"]["zip"],
                        "city": user_city,
                        "order_count": len(user_orders),
                        "pending_count": pending_cnt,
                        "delivered_count": delivered_cnt,
                        "gift_card_balance": round(gift_balance, 2),
                    },
                )
            )
        candidates.sort(key=lambda pair: pair[0])
        capped = min(max(1, limit), 100)
        return {
            "total_users": len(users_map),
            "matched_users": len(candidates),
            "cities": all_cities,
            "users": [item for _, item in candidates[:capped]],
        }

    async def open_session(self, req: OpenSessionRequest) -> dict[str, Any]:
        """验证买家身份并开启或恢复一个持久化对话运行时。"""
        if req.email:
            identity_tool = "find_user_id_by_email"
            identity_args = {"email": req.email.strip()}
        elif req.first_name and req.last_name and req.zip:
            identity_tool = "find_user_id_by_name_zip"
            identity_args = {
                "first_name": req.first_name.strip(),
                "last_name": req.last_name.strip(),
                "zip": req.zip.strip(),
            }
        else:
            raise BusinessError("请提供邮箱，或提供完整的姓、名与邮编", code="invalid_arguments")

        session_id = f"web-{uuid4().hex[:10]}"
        thread_id = req.thread_id or f"thread-{uuid4().hex[:10]}"
        trace = Trace(self.demo_dir, session_id, run_id="web-demo")
        stack = AsyncExitStack()
        try:
            archive = stack.enter_context(Archive(self.archive_path))
            checkpointer = await stack.enter_async_context(open_checkpointer(self.checkpoint_path))
            model = await stack.enter_async_context(self.model_factory(self.config.root / ".env"))
            gateway = ToolGateway(self.backend, trace, self.skills)
            llm = LLMClient(self.config, trace, model)
            runner = SubAgentRunner(
                build_registry(self.skills), gateway, llm, max_steps=self.config.agent.max_steps
            )
            coordinator = Coordinator(
                gateway,
                runner,
                llm,
                max_rounds=self.config.agent.max_rounds,
                data_max_chars=self.config.context.data_max_chars,
            )
            compiler = ContextCompiler(
                archive,
                llm,
                max_chars=self.config.context.max_chars,
                recent_turns=self.config.context.recent_turns,
                summary_tier=self.config.context.summary_tier,
            )
            runtime = PersistentRuntime(
                coordinator,
                checkpointer,
                archive,
                thread_id=thread_id,
                compiler=compiler,
            )
            await runtime.open_session(identity_tool, identity_args)
            user_id = runtime.state.session.user_id
            assert user_id is not None
        except Exception:
            await stack.aclose()
            raise

        active = ActiveDemoSession(
            session_id=session_id,
            thread_id=thread_id,
            user_id=user_id,
            runtime=runtime,
            gateway=gateway,
            trace=trace,
            archive=archive,
            stack=stack,
        )
        self.sessions[session_id] = active
        self._trace_cursors[session_id] = len(_read_jsonl(trace.path))
        return self.session_state(session_id)

    def _get_session(self, session_id: str) -> ActiveDemoSession:
        """取得已打开的演示会话，不存在时抛出 404。"""
        active = self.sessions.get(session_id)
        if active is None:
            raise HTTPException(status_code=404, detail="会话不存在或已重置，请重新登录买家")
        return active

    def session_state(self, session_id: str) -> dict[str, Any]:
        """汇总当前会话的用户资料、订单、结构化画像、任务状态与用量统计。"""
        active = self._get_session(session_id)
        user = self.backend.query(active.user_id, "get_user_details", {"user_id": active.user_id})
        orders = [
            self.backend.query(active.user_id, "get_order_details", {"order_id": oid})
            for oid in reversed(user.get("orders") or [])
        ]
        profile = self.backend.query(active.user_id, "get_user_profile", {"include_session": True})
        tasks = active.runtime.state.tasks.snapshot() if active.runtime.state else []
        displayed = active.runtime.state.last_display if active.runtime.state else []
        usage = _usage_summary(self.demo_dir / "usage.jsonl", session_id)
        return {
            "session_id": active.session_id,
            "thread_id": active.thread_id,
            "user": user,
            "orders": orders,
            "profile": profile,
            "tasks": tasks,
            "displayed": displayed,
            "messages": active.messages,
            "events": active.events[-60:],
            "confirmation_results": active.last_confirmation_results,
            "usage": usage,
        }

    async def chat(self, session_id: str, message: str) -> dict[str, Any]:
        """向当前持久化运行时发送一条买家消息，返回回复与实时观测快照。"""
        active = self._get_session(session_id)
        async with active.lock:
            cursor = self._trace_cursors.get(session_id, 0)
            with active.trace.span("turn", f"web-turn-{len(active.messages) // 2 + 1}"):
                out = await active.runtime.send_message(message)
            new_events, new_cursor = _collect_turn_events(active.trace.path, cursor)
            self._trace_cursors[session_id] = new_cursor
            active.events.extend(new_events)
            active.last_confirmation_results = out.get("confirmation_results") or []
            active.messages.append({"role": "user", "content": message})
            active.messages.append(
                {
                    "role": "assistant",
                    "content": out.get("reply", ""),
                    "displayed": out.get("displayed") or [],
                    "confirmation_results": active.last_confirmation_results,
                }
            )
            state = self.session_state(session_id)
            state["turn_events"] = new_events
            return state

    def browse_products(
        self,
        *,
        session_id: str | None = None,
        query: str = "",
        category: str | None = None,
        max_price: float | None = None,
        use_profile: bool = True,
        limit: int = 16,
    ) -> dict[str, Any]:
        """浏览或检索商品目录；已登录会话支持结合实时画像过滤排序。"""
        if session_id and session_id in self.sessions:
            uid = self.sessions[session_id].user_id
        else:
            snap = self.backend.export_snapshot()
            uid = next(iter(snap["users"]))
            use_profile = False
        result = self.backend.query(
            uid,
            "search_products",
            {
                "query": query,
                "category": category or None,
                "max_price": max_price,
                "in_stock_only": True,
                "use_profile": use_profile,
                "limit": min(max(1, limit), 20),
            },
        )
        categories = sorted(self.backend.query(uid, "list_all_product_types", {}).keys())
        return {**result, "categories": categories}

    def upsert_profile(self, session_id: str, req: UpsertProfileRequest) -> dict[str, Any]:
        """在左侧面板手动维护结构化用户画像。"""
        active = self._get_session(session_id)
        self.backend.upsert_preference(active.user_id, req.model_dump())
        return self.session_state(session_id)

    def seed_demo_profile(self, session_id: str) -> dict[str, Any]:
        """一键写入 3 条典型长期偏好，便于现场演示画像避雷与排序效果。"""
        active = self._get_session(session_id)
        for pref in DEMO_PROFILE_PRESET:
            self.backend.upsert_preference(active.user_id, pref)
        return self.session_state(session_id)

    def deliver_order(self, order_id: str, session_id: str | None = None) -> dict[str, Any]:
        """演示台辅助按钮：将待发货订单一键推进为已送达，以便现场体验售后闭环。"""
        order = self.backend.deliver_order(order_id)
        payload: dict[str, Any] = {"order": order}
        if session_id and session_id in self.sessions:
            payload["state"] = self.session_state(session_id)
        return payload


def create_app(
    config_path: Path = Path("config.toml"),
    *,
    demo_dir: Path | None = None,
    model_factory: Callable[[Path], Any] | None = None,
    seed_snapshot: dict[str, Any] | None = None,
) -> FastAPI:
    """创建 TTWill 实时演示 FastAPI 应用实例。

    Args:
        config_path: 运行配置路径。
        demo_dir: 演示库与检查点目录；省略时落在 runs/web-demo。
        model_factory: 可选模型工厂，默认使用 CompatibleModel。
        seed_snapshot: 可选自定义种子数据，供离线测试使用。

    Returns:
        挂载全部 REST 接口与静态单页前端的 FastAPI 应用。
    """
    config = load_config(config_path)
    target_dir = demo_dir or (config.runs_dir / "web-demo")
    manager = DemoManager(
        config,
        target_dir,
        model_factory=model_factory,
        seed_snapshot=seed_snapshot,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        """在服务退出时关闭全部演示会话与数据库连接。"""
        try:
            yield
        finally:
            await manager.close_all()

    app = FastAPI(title="TTWill Live Demo", lifespan=lifespan)
    app.state.manager = manager

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        """健康检查接口。"""
        return {"status": "ok"}

    @app.get("/api/demo/users")
    async def list_users(
        q: str = Query(default=""),
        city: str | None = Query(default=None),
        segment: str = Query(default="all"),
        limit: int = Query(default=40, ge=1, le=100),
    ) -> dict[str, Any]:
        """列出可供模拟登录的买家，支持按账户特征、城市与关键词筛选全部买家库。"""
        return manager.preset_users(query=q, city=city, segment=segment, limit=limit)

    @app.post("/api/session/open")
    async def open_session(req: OpenSessionRequest) -> dict[str, Any]:
        """验证买家身份并建立或恢复会话。"""
        try:
            return await manager.open_session(req)
        except BusinessError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/session/{session_id}/state")
    async def get_state(session_id: str) -> dict[str, Any]:
        """拉取当前会话的完整业务与观测状态。"""
        return manager.session_state(session_id)

    @app.post("/api/chat")
    async def send_chat(req: ChatRequest) -> dict[str, Any]:
        """向 Agent 发送一条买家消息。"""
        try:
            return await manager.chat(req.session_id, req.message)
        except BusinessError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/products")
    async def list_products(
        session_id: str | None = Query(default=None),
        q: str = Query(default=""),
        category: str | None = Query(default=None),
        max_price: float | None = Query(default=None),
        use_profile: bool = Query(default=True),
        limit: int = Query(default=16, ge=1, le=20),
    ) -> dict[str, Any]:
        """按关键词、品类、预算与可选画像浏览商品库。"""
        return manager.browse_products(
            session_id=session_id,
            query=q,
            category=category,
            max_price=max_price,
            use_profile=use_profile,
            limit=limit,
        )

    @app.post("/api/session/{session_id}/profile")
    async def upsert_profile(session_id: str, req: UpsertProfileRequest) -> dict[str, Any]:
        """在演示面板增删用户结构化画像。"""
        try:
            return manager.upsert_profile(session_id, req)
        except (BusinessError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/session/{session_id}/profile/seed")
    async def seed_profile(session_id: str) -> dict[str, Any]:
        """一键注入 3 条演示长期偏好。"""
        return manager.seed_demo_profile(session_id)

    @app.post("/api/demo/orders/{order_id}/deliver")
    async def deliver_order(
        order_id: str, session_id: str | None = Query(default=None)
    ) -> dict[str, Any]:
        """演示台一键模拟订单发货签收（pending -> delivered）。"""
        normalized = order_id if order_id.startswith("#") else f"#{order_id}"
        try:
            return manager.deliver_order(normalized, session_id=session_id)
        except BusinessError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/demo/reset")
    async def reset_demo() -> dict[str, Any]:
        """重置演示数据库与活跃会话。"""
        return await manager.reset_demo()

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        """返回单页三栏演示前端页面。"""
        return FileResponse(STATIC_DIR / "index.html")

    return app
