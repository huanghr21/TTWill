"""组装命令行业务入口使用的后端、网关和会话轨迹。"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from ttwill.agents.retail import build_registry
from ttwill.backend import RetailBackend
from ttwill.bench.policy import extract_policy
from ttwill.bench.retail import load_retail_bundle
from ttwill.config import AppConfig, ModelConfig, load_config
from ttwill.core.context import ContextCompiler
from ttwill.core.coordinator import ConversationState, Coordinator
from ttwill.core.runtime import PersistentRuntime
from ttwill.core.subagent import DispatchTask, SubAgentRunner
from ttwill.gateway import CallContext, SessionContext, ToolGateway
from ttwill.gateway.skills import SkillCatalog
from ttwill.llm import FakeModel, LLMClient
from ttwill.persistence import Archive
from ttwill.persistence.checkpoints import open_checkpointer
from ttwill.tracing import Trace


def load_demo_config(config_path: Path) -> AppConfig:
    """为假模型演示复制运行配置，将各模型档位绑定为零费用的 fake-demo。

    Args:
        config_path: 用户运行配置路径；仅复用目录、超时、业务与上下文预算等设置。

    Returns:
        模型名称及价格已隔离的配置副本，不含真实服务地址或密钥变量名。
        原配置文件保持不变，真实运行入口仍直接使用 load_config。

    Raises:
        ConfigError: 原运行配置字段缺失或取值无效。
        OSError: 配置文件无法读取。
    """
    config = load_config(config_path)
    return replace(
        config,
        models={
            tier: ModelConfig(
                "fake-demo",
                input_cost_per_million=0,
                output_cost_per_million=0,
                cached_input_cost_per_million=0,
            )
            for tier in config.models
        },
    )


def load_skills(root: Path, *, exclude_confirmation: bool = True) -> SkillCatalog:
    """从配置根目录读取 Skill 声明及固定来源中的政策原文。

    Args:
        root: 含 skills/ 与 data/source/ 的项目根目录。
        exclude_confirmation: 是否排除确认条款；C / D 组为 True，A / D − 确认传 False。

    Returns:
        已校验章节引用并应用对应协议条款排除清单的静态 Skill 目录。

    Raises:
        OSError: 来源文件或 Skill 目录无法读取。
        ValueError: 来源校验失败、政策结构或 Skill 声明无效。
    """
    bundle = load_retail_bundle(root / "data" / "source")
    sections, exclusions = extract_policy(bundle.policy, exclude_confirmation=exclude_confirmation)
    return SkillCatalog(root / "skills", sections, exclusions)


def _demo_tool_response(name: str, arguments: dict, call_id: str) -> dict:
    """构造一次只调用一个工具的假模型响应。

    Args:
        name: 当前脚本步骤调用的工具名称。
        arguments: 工具参数，按 JSON 编码后交给真实工具循环处理。
        call_id: 本次调用标识，供消息历史关联工具结果。

    Returns:
        含固定假模型名称、单个工具调用和演示用量的完整响应。
    """
    return {
        "model": "fake-demo",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments, ensure_ascii=False),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 6},
    }


def _demo_confirmation_response(operation_ids: list[str]) -> dict:
    """为演示中明确的“确认”原话生成逐操作确认模型响应。

    Args:
        operation_ids: 演示上一回复已经展示的准备操作标识。

    Returns:
        固定演示使用的 Chat Completions 响应，不执行实际提交。
    """
    return {
        "model": "fake-demo",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        [
                            {
                                "operation_id": operation_id,
                                "decision": "confirm",
                                "reason": "演示用户明确确认上一回复展示的取消操作",
                            }
                            for operation_id in operation_ids
                        ],
                        ensure_ascii=False,
                    ),
                },
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 6},
    }


def _coordinator_demo_responses(
    state: ConversationState, email: str, order_id: str
) -> Iterator[dict]:
    """依次生成两轮协调脚本，分派标识取自运行时代码创建的任务。

    Args:
        state: 当前对话状态；新增任务生效后才读取其稳定标识。
        email: 固定种子用户的身份验证邮箱。
        order_id: 要取消的固定种子待发货订单。

    Yields:
        第一轮验证身份、建立任务、完成计划、分派和回复，第二轮完成计划与
        回复所需的单工具假模型响应；不生成模型提交调用。
    """
    yield _demo_tool_response("find_user_id_by_email", {"email": email}, "identity")
    yield _demo_tool_response(
        "update_tasks",
        {
            "changes": [
                {
                    "operation": "add",
                    "capability": "order_service",
                    "action": "cancel_pending_order",
                    "order_id": order_id,
                    "instruction": f"取消订单 {order_id}，原因是不再需要，准备后等待用户确认。",
                }
            ]
        },
        "plan",
    )
    yield _demo_tool_response("complete_plan", {}, "complete-plan-1")
    yield _demo_tool_response("dispatch_tasks", {"task_ids": list(state.tasks.tasks)}, "dispatch")
    yield _demo_tool_response(
        "reply", {"message": "已准备取消订单，请核对以下详情后确认。"}, "reply-1"
    )
    yield _demo_tool_response("complete_plan", {}, "complete-plan-2")
    yield _demo_confirmation_response(
        [operation_id for task in state.tasks.tasks.values() for operation_id in task.operation_ids]
    )
    yield _demo_tool_response("reply", {"message": "已核验本次办理结果。"}, "reply-2")


async def run_coordinator_demo(config_path: Path) -> dict:
    """在独立业务库上演示请求、展示、用户确认与代码提交核验的两轮对话。

    Args:
        config_path: 含 flash 档位与 Agent 循环预算的 TOML 配置路径，种子和
            Skill 资源均相对于配置所在目录读取。

    Returns:
        含 turns、database 和 trace 的字典。turns 按顺序保存准备待确认与
        用户确认后的完整回复和任务快照；正常情况下第二轮写任务为 done。

    Raises:
        ValueError: 配置、种子、Skill 或模型脚本与运行接口不匹配。
        LLMError: 假模型响应脚本已耗尽，或响应结构不合格。
        OSError: 资源无法读取，或业务库、运行记录无法写入。
    """
    config = load_demo_config(config_path)
    bundle = load_retail_bundle(config.root / "data" / "source")
    skills = load_skills(config.root)
    order = next(
        order
        for order in bundle.database["orders"].values()
        if order["status"] == "pending" and len(order["payment_history"]) == 1
    )
    user = bundle.database["users"][order["user_id"]]
    order_id = order["order_id"]
    run_id = f"coordinator-demo-{uuid4().hex}"
    state = ConversationState(SessionContext(uuid4().hex))
    trace = Trace(config.runs_dir / run_id, state.session.session_id, run_id=run_id)
    database = trace.run_dir / "business.sqlite"
    backend = RetailBackend(database, ttl_seconds=config.backend.operation_ttl_seconds)
    try:
        backend.initialize(bundle.database)
        gateway = ToolGateway(backend, trace, skills)
        child_calls = [
            ("get_order_details", {"order_id": order_id}),
            ("load_skill", {"name": "cancel_pending_order"}),
            ("cancel_pending_order", {"order_id": order_id, "reason": "no longer needed"}),
            ("finish", {"missing": [], "note": "取消已准备，请用户核对并确认。"}),
        ]
        child_llm = LLMClient(
            config,
            trace,
            FakeModel(
                _demo_tool_response(name, args, f"child-{index}")
                for index, (name, args) in enumerate(child_calls)
            ),
        )
        runner = SubAgentRunner(
            build_registry(skills), gateway, child_llm, max_steps=config.agent.max_steps
        )
        coordinator_llm = LLMClient(
            config,
            trace,
            FakeModel(_coordinator_demo_responses(state, user["email"], order_id)),
        )
        coordinator = Coordinator(
            gateway,
            runner,
            coordinator_llm,
            max_rounds=config.agent.max_rounds,
            data_max_chars=config.context.data_max_chars,
        )
        with trace.span("session", "协调者两轮假模型演示"):
            first = await coordinator.handle_turn(
                state, f"我的邮箱是 {user['email']}，请取消订单 {order_id}，原因是不再需要。"
            )
            second = await coordinator.handle_turn(state, "确认")
        return {"turns": [first, second], "database": str(database), "trace": str(trace.path)}
    finally:
        backend.close()


async def run_agent_demo(config_path: Path, capability: str) -> dict:
    """在独立业务库上演示子 Agent 查询、加载 Skill 和准备操作。

    Args:
        config_path: 含 flash 档位的配置路径，资源目录相对于其所在目录。
        capability: order_service 演示取消待发货订单，after_sales 演示退货。

    Returns:
        含 result、database 和 trace 的字典；结果停在待确认状态，业务数据未提交。

    Raises:
        ValueError: 能力名称、配置、种子或 Skill 声明无效。
        OSError: 资源无法读取，或业务库、运行记录无法写入。
    """
    if capability not in {"order_service", "after_sales"}:
        raise ValueError(f"未知演示能力：{capability}")
    config = load_demo_config(config_path)
    bundle = load_retail_bundle(config.root / "data" / "source")
    skills = load_skills(config.root)
    desired_status = "pending" if capability == "order_service" else "delivered"
    order = next(
        order for order in bundle.database["orders"].values() if order["status"] == desired_status
    )
    user = bundle.database["users"][order["user_id"]]
    action = (
        "cancel_pending_order" if capability == "order_service" else "return_delivered_order_items"
    )
    arguments = {"order_id": order["order_id"]}
    if capability == "order_service":
        arguments["reason"] = "no longer needed"
    else:
        arguments.update(
            item_ids=[item["item_id"] for item in order["items"]],
            payment_method_id=order["payment_history"][0]["payment_method_id"],
        )
    calls = [
        ("get_order_details", {"order_id": order["order_id"]}),
        ("load_skill", {"name": skills.required_skill(action)}),
        (action, arguments),
        ("finish", {"missing": [], "note": "已准备操作，请核对详情后确认。"}),
    ]
    responses = [
        {
            "model": "fake-demo",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"demo-{index}",
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(args, ensure_ascii=False),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 6},
        }
        for index, (name, args) in enumerate(calls)
    ]
    run_id = f"agent-demo-{uuid4().hex}"
    session = SessionContext(uuid4().hex)
    trace = Trace(config.runs_dir / run_id, session.session_id, run_id=run_id)
    database = trace.run_dir / "business.sqlite"
    backend = RetailBackend(database, ttl_seconds=config.backend.operation_ttl_seconds)
    try:
        backend.initialize(bundle.database)
        gateway = ToolGateway(backend, trace, skills)
        llm = LLMClient(config, trace, FakeModel(responses))
        runner = SubAgentRunner(
            build_registry(skills), gateway, llm, max_steps=config.agent.max_steps
        )
        with trace.span("session", "子 Agent 假模型演示"):
            with trace.span("turn", "第 1 轮", turn=1):
                gateway.call(
                    CallContext(session, "coordinator", uuid4().hex),
                    "find_user_id_by_email",
                    {"email": user["email"]},
                )
                result = await runner.run(
                    session,
                    capability,
                    DispatchTask(
                        task_id="demo-task",
                        instruction=f"准备 {action}：{json.dumps(arguments, ensure_ascii=False)}",
                        is_write=True,
                    ),
                )
        return {"result": result, "database": str(database), "trace": str(trace.path)}
    finally:
        backend.close()


async def run_runtime_demo(config_path: Path) -> dict:
    """演示关闭运行时后重开同一业务任务、重验身份和重新展示待确认操作。

    第一段聊天准备取消订单后关闭数据库与检查点连接；第二段重新打开这些
    文件，先重新展示，再接收下一条真实确认并由代码提交、核验。

    Args:
        config_path: 包含模型档位、循环和上下文预算的 TOML 配置路径，种子
            与 Skill 资源相对于配置所在目录读取。

    Returns:
        包含 turns、database、checkpoint、archive、traces 的字典；三轮结果
        依次是首次展示、恢复后重新展示、用户确认后的提交核验。

    Raises:
        ValueError: 配置、业务种子、Skill 或假模型脚本不符合运行接口。
        LLMError: 假模型响应脚本耗尽或返回格式不合法。
        OSError: 资源无法读取，或业务库、检查点、档案、轨迹无法写入。
    """
    config = load_demo_config(config_path)
    bundle = load_retail_bundle(config.root / "data" / "source")
    skills = load_skills(config.root)
    order = next(
        order
        for order in bundle.database["orders"].values()
        if order["status"] == "pending" and len(order["payment_history"]) == 1
    )
    order_id = order["order_id"]
    user = bundle.database["users"][order["user_id"]]
    run_id = f"runtime-demo-{uuid4().hex}"
    run_dir = config.runs_dir / run_id
    database = run_dir / "business.sqlite"
    checkpoint = run_dir / "checkpoints.sqlite"
    archive_path = run_dir / "archive.sqlite"
    turns, traces = [], []
    for session_index in range(2):
        trace = Trace(run_dir, uuid4().hex, run_id=run_id)
        traces.append(str(trace.path))
        backend = RetailBackend(database, ttl_seconds=config.backend.operation_ttl_seconds)
        try:
            if session_index == 0:
                backend.initialize(bundle.database)
            gateway = ToolGateway(backend, trace, skills)
            child_calls = (
                [
                    ("get_order_details", {"order_id": order_id}),
                    ("load_skill", {"name": skills.required_skill("cancel_pending_order")}),
                    (
                        "cancel_pending_order",
                        {"order_id": order_id, "reason": "no longer needed"},
                    ),
                    ("finish", {"missing": [], "note": "请核对取消订单详情。"}),
                ]
                if session_index == 0
                else []
            )
            child_llm = LLMClient(
                config,
                trace,
                FakeModel(
                    _demo_tool_response(name, args, f"runtime-child-{index}")
                    for index, (name, args) in enumerate(child_calls)
                ),
            )
            runner = SubAgentRunner(
                build_registry(skills), gateway, child_llm, max_steps=config.agent.max_steps
            )

            def responses() -> Iterator[dict]:
                """按当前段聊天生成工具脚本，派工时读取检查点恢复的任务标识。

                Yields:
                    首段的任务规划、分派和回复，或续办段的重新展示及确认后回复。
                """
                if session_index == 0:
                    yield _demo_tool_response(
                        "update_tasks",
                        {
                            "changes": [
                                {
                                    "operation": "add",
                                    "capability": "order_service",
                                    "action": "cancel_pending_order",
                                    "order_id": order_id,
                                    "instruction": f"取消订单 {order_id}，原因是不再需要。",
                                }
                            ]
                        },
                        "runtime-plan",
                    )
                    yield _demo_tool_response("complete_plan", {}, "runtime-complete-1")
                    yield _demo_tool_response(
                        "dispatch_tasks",
                        {"task_ids": list(runtime.state.tasks.tasks)},
                        "runtime-dispatch",
                    )
                    yield _demo_tool_response(
                        "reply", {"message": "请核对取消详情。"}, "runtime-reply-1"
                    )
                else:
                    yield _demo_tool_response("complete_plan", {}, "runtime-complete-2")
                    yield _demo_tool_response(
                        "reply", {"message": "续办需要重新核对以下详情。"}, "runtime-reply-2"
                    )
                    yield _demo_tool_response("complete_plan", {}, "runtime-complete-3")
                    yield _demo_confirmation_response(
                        [
                            operation_id
                            for task in runtime.state.tasks.tasks.values()
                            for operation_id in task.operation_ids
                        ]
                    )
                    yield _demo_tool_response(
                        "reply", {"message": "已核验取消结果。"}, "runtime-reply-3"
                    )

            coordinator_llm = LLMClient(config, trace, FakeModel(responses()))
            coordinator = Coordinator(
                gateway,
                runner,
                coordinator_llm,
                max_rounds=config.agent.max_rounds,
                data_max_chars=config.context.data_max_chars,
            )
            with Archive(archive_path) as archive:
                compiler = ContextCompiler(
                    archive,
                    coordinator_llm,
                    max_chars=config.context.max_chars,
                    recent_turns=config.context.recent_turns,
                    summary_tier=config.context.summary_tier,
                )
                async with open_checkpointer(checkpoint) as checkpointer:
                    runtime = PersistentRuntime(
                        coordinator,
                        checkpointer,
                        archive,
                        thread_id=run_id,
                        compiler=compiler,
                    )
                    with trace.span("session", "可恢复运行时假模型演示"):
                        await runtime.open_session(
                            "find_user_id_by_email", {"email": user["email"]}
                        )
                        if session_index == 0:
                            turns.append(
                                await runtime.send_message(
                                    f"请取消订单 {order_id}，原因是不再需要。"
                                )
                            )
                        else:
                            turns.append(await runtime.send_message("继续办理"))
                            turns.append(await runtime.send_message("确认"))
        finally:
            backend.close()
    return {
        "turns": turns,
        "database": str(database),
        "checkpoint": str(checkpoint),
        "archive": str(archive_path),
        "traces": traces,
    }


@contextmanager
def business_runtime(
    config_path: Path, database: Path
) -> Iterator[tuple[ToolGateway, SessionContext]]:
    """打开已有业务库，为本次命令创建会话与轨迹，结束时释放数据库连接。

    Args:
        config_path: TOML 运行配置路径，轨迹目录以该配置所在目录为基准解析。
        database: 已初始化的 SQLite 业务库文件路径。

    Yields:
        按顺序包含以下对象的二元组：
            gateway: 连接业务库并记录工具调用轨迹的网关。
            session: 本次命令使用的会话，初始未验证身份。

    Raises:
        FileNotFoundError: 业务库或配置文件不存在。
        ConfigError: 配置字段缺失或取值不符合约定。
    """
    if not database.is_file():
        raise FileNotFoundError(f"业务库不存在，请先初始化：{database}")
    config = load_config(config_path)
    skills = load_skills(config.root)
    backend = RetailBackend(database, ttl_seconds=config.backend.operation_ttl_seconds)
    run_id = f"business-{uuid4().hex}"
    session = SessionContext(uuid4().hex)
    try:
        trace = Trace(config.runs_dir / run_id, session.session_id, run_id=run_id)
        with trace.span("session", "命令行业务操作"):
            with trace.span("turn", "第 1 轮", turn=1):
                yield ToolGateway(backend, trace, skills), session
    finally:
        backend.close()
