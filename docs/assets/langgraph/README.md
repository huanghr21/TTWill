# LangGraph 运行时图解

两幅图由 Graphviz 生成，`.dot` 为源文件，改文字后重跑即可。

| 文件 | 内容 |
| --- | --- |
| `runtime-graph` | `PersistentRuntime` 的整张 LangGraph 图：`restore → wait → begin → advance`，以及 `advance` 的自环与回到 `wait` 的边 |
| `two-phase-write` | 写操作跨两轮的两阶段确认：子 Agent 只准备 → 卡片展示 → `wait` 暂停 → 用户确认 → 判定 → 提交 → 核验 |

重新生成：

```bash
dot -Tpng -Gdpi=170 runtime-graph.dot -o runtime-graph.png
dot -Tpng -Gdpi=170 two-phase-write.dot -o two-phase-write.png
```

字体使用 `Noto Sans CJK SC`；系统没有时替换 `.dot` 里的 `fontname`。
