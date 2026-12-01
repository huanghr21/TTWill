"""按实验组别（A / C / D / D_no_confirm）组装共用同一后端与模型层的运行时。"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from ttwill.agents.retail import build_registry
from ttwill.backend import RetailBackend
from ttwill.baselines.group_a import GroupARuntime
from ttwill.baselines.group_c import SingleAgentTaskCoordinator
from ttwill.baselines.group_d_no_confirm import NoConfirmCoordinator
from ttwill.bench.agent import ConversationalRuntime
from ttwill.bench.retail import RetailBundle
from ttwill.bootstrap import load_skills
from ttwill.config import AppConfig
from ttwill.core.context import ContextCompiler
from ttwill.core.coordinator import Coordinator
from ttwill.core.runtime import PersistentRuntime
from ttwill.core.subagent import SubAgentRunner
from ttwill.gateway import ToolGateway
from ttwill.llm import CompatibleModel, LLMClient
from ttwill.persistence import Archive
from ttwill.persistence.checkpoints import open_checkpointer
from ttwill.tracing import Trace

VALID_GROUPS = ("A", "C", "D", "D_no_confirm")


def validate_group(group: str) -> str:
    """校验实验组别名称。"""
    if group not in VALID_GROUPS:
        raise ValueError(f"未知实验组别：{group}（支持 {', '.join(VALID_GROUPS)}）")
    return group


@asynccontextmanager
async def open_group_runtime(
    group: str,
    config: AppConfig,
    bundle: RetailBundle,
    output: Path,
    trace: Trace,
    thread_id: str,
    *,
    model_factory=CompatibleModel,
) -> AsyncIterator[tuple[ConversationalRuntime, RetailBackend]]:
    """按实验组别构造独立业务库与对话运行时，退出时关闭数据库与模型连接。

    D 组完全沿用冻结本体组装；A 组与 D − 确认保留确认政策原文；C 组复用全部任务与护栏。

    Args:
        group: 实验组别（A、C、D 或 D_no_confirm）。
        config: 本体配置与项目资源根目录。
        bundle: 固定中文种子数据库。
        output: 本次尝试独有的产物目录。
        trace: 带运行关联标识的统一轨迹。
        thread_id: 检查点及档案使用的任务线程标识。
        model_factory: 模型连接上下文工厂，默认使用 CompatibleModel（便于离线测试注入）。

    Yields:
        `(runtime, backend)` 二元组，其中 runtime 满足 `ConversationalRuntime` 协议。
    """
    validate_group(group)
    exclude_confirmation = group in {"C", "D"}
    backend = RetailBackend(
        output / "business.sqlite", ttl_seconds=config.backend.operation_ttl_seconds
    )
    try:
        backend.initialize(bundle.database)
        skills = load_skills(config.root, exclude_confirmation=exclude_confirmation)
        gateway = ToolGateway(backend, trace, skills)
        async with model_factory(config.root / ".env") as model:
            llm = LLMClient(config, trace, model)
            if group == "A":
                yield (
                    GroupARuntime(
                        gateway,
                        llm,
                        thread_id=thread_id,
                        max_steps=max(16, config.agent.max_steps),
                        max_chars=config.context.max_chars,
                    ),
                    backend,
                )
                return

            if group == "C":
                coordinator: Coordinator = SingleAgentTaskCoordinator(
                    gateway,
                    llm,
                    max_rounds=config.agent.max_rounds + config.agent.max_steps,
                    data_max_chars=config.context.data_max_chars,
                )
            elif group == "D_no_confirm":
                child = SubAgentRunner(
                    build_registry(skills), gateway, llm, max_steps=config.agent.max_steps
                )
                coordinator = NoConfirmCoordinator(
                    gateway,
                    child,
                    llm,
                    max_rounds=config.agent.max_rounds,
                    data_max_chars=config.context.data_max_chars,
                )
            else:
                child = SubAgentRunner(
                    build_registry(skills), gateway, llm, max_steps=config.agent.max_steps
                )
                coordinator = Coordinator(
                    gateway,
                    child,
                    llm,
                    max_rounds=config.agent.max_rounds,
                    data_max_chars=config.context.data_max_chars,
                )

            with Archive(output / "archive.sqlite") as archive:
                compiler = ContextCompiler(
                    archive,
                    llm,
                    max_chars=config.context.max_chars,
                    recent_turns=config.context.recent_turns,
                    summary_tier=config.context.summary_tier,
                )
                async with open_checkpointer(output / "checkpoints.sqlite") as saver:
                    yield (
                        PersistentRuntime(
                            coordinator, saver, archive, thread_id=thread_id, compiler=compiler
                        ),
                        backend,
                    )
    finally:
        backend.close()
