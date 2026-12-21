# LangGraph 运行时图解

[项目主页](../../../README.zh-CN.md) · [开发手册](../../DEV_GUIDE.md)

## 会话与任务恢复

`PersistentRuntime` 恢复检查点后等待用户消息。`advance` 可以继续推进任务，也可以回到 `wait`，等待下一轮输入。

![LangGraph 会话节点与状态转移](runtime-graph.png)

## 两阶段写入

子 Agent 准备操作，系统展示确认卡片后暂停。下一轮收到用户回复，系统检查授权范围，提交后再从业务库读取结果核验。

![从准备和确认到提交与核验](two-phase-write.png)

## 重新生成图像

在此目录运行 Graphviz。

```bash
dot -Tpng -Gdpi=170 runtime-graph.dot -o runtime-graph.png
dot -Tpng -Gdpi=170 two-phase-write.dot -o two-phase-write.png
```

字体使用 `Noto Sans CJK SC`；系统没有时替换 `.dot` 里的 `fontname`。
