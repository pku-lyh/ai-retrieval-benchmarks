# AI Retrieval Benchmarks

用 Python 3.10+ 在仓库根目录运行。三个 `replay.py` 都只用标准库，离线执行，校验失败时返回非零状态。

| 期次与入口 | 口径 | 可以复算的结论 |
| --- | --- | --- |
| [08 · PDF 表格检索](week08_pdf_table_rag/replay.py) | Marker 冻结实测特征，11 道表格题 | 固定切块换成表格感知切块，BM25 严格 Top-3 命中从 **0/11 到 6/11** |
| [09 · GraphRAG 成本](week09_graphrag_cost/replay.py) | 1,000 万 tokens，无缓存估算 | 相对同阶段混合检索，首次建库 **205.76×**，Global 单问 **356.33×**，Local 单问 **1.44×** |
| [10 · MCP 工具路由](week10_mcp_tool_rag/replay.py) | 10 次模型调用，按两种缓存情景估算 | 无命中时 50 个全塞是选 5 个复用的 **3.87×**。有前缀复用时，10 个里逐轮换 5 个比固定带齐 10 个 **贵 15.54%** |

```sh
python3 week08_pdf_table_rag/replay.py
python3 week09_graphrag_cost/replay.py
python3 week10_mcp_tool_rag/replay.py
```

09、10 使用 Decimal 和固定算例单价。每百万 tokens 按输入 0.40、缓存读取 0.10、输出 1.60、嵌入 0.02 美元计算，各期只计下文列出的项目。脚本不会调用模型、查询实时价格或比较任务成功率。

## 08 · PDF 里明明有这个数，为什么搜不到？

同一批 Marker 1.10.1 输出，同一套 BM25。只换表格处理方式，11 道表格题里，有 6 道原先搜不到的题进了前三。

| 切块方式 | 全库块数 | 严格命中 Top-3 |
| --- | ---: | ---: |
| A · 500 字符硬切，相邻重叠 50 字符 | 395 | 0/11 |
| B · 整行分块、重印列头、按条件继承续表表头 | 325 | **6/11** |

**什么才算命中？** 前三里至少有一个块来自目标文档，同时包含正确的行名、列路径和精确值。搜到对的金额却认错了期次，仍记为失败。只统计表格题，排除原题集中的一道公式题。

### 1. 用 CPU 离线复算

在仓库根目录执行，需要 Python 3.10+，只用标准库。

```sh
python3 week08_pdf_table_rag/replay.py
```

逐题打印结果，并自动执行两次突变测试。F02 原本命中，分别把上期改成本期、把上期金额换成本期金额，保持查询与排名不动，两次都应判错。数据损坏、结果漂移或突变漏检时，进程以非零状态退出。

[冻结特征](week08_pdf_table_rag/frozen.json)保留全库每块的文档、位置、完整词数、查询词频和相关表格候选单元格。脚本重算文档频率、BM25 排名和证据覆盖，不依赖预存名次。离线入口只支持这 11 题，不重新解析 PDF。

### 2. 从公开 PDF 重跑

在仓库根目录执行，需要 Python 3.10+、[uv](https://docs.astral.sh/uv/) 和网络。首次会下载解析依赖、模型权重及三份 PDF，建议使用有足够显存的 Linux GPU 环境。

```sh
python3 week08_pdf_table_rag/from_source.py
```

脚本按 [cases.json](week08_pdf_table_rag/cases.json) 校验原件 SHA-256，调用 Marker 生成 Markdown，再切块、建索引、评分。临时目录随运行结束清理。已有同名 Markdown 时可附加 `--markdown 目录` 跳过下载和解析。附加 `--save 新文件路径` 可另存特征，原有文件不会被覆盖。

冻结样本来自 NVIDIA L4。解析器、模型权重、硬件和运行环境可能改变提取结果，重跑按实际命中数报告。两组都在全库检索，BM25 取 k1 = 1.5、b = 0.75，同分按块序号升序。

### 还漏了哪五题？

- **F01、F04 有完整证据，排名仍在前三之外。** 先查目标块排名。以 F01 为例，净利润和本期列头已在同一块，继续调整表头也无法保证它排进前三。
- **R04、O02、O04 没有完整证据块。** 对照原件检查行名、合并列和表头。续表继承依赖列结构与页间文本，可能误拼。B 允许单条长行超过 500 字符，几项改动的贡献没有单独测量。

这组结果只检验给定样本的检索证据，不代表生成答案准确率或其他解析器的表现。

### PDF 原件

共 31 页。题目、页码、行列和目标值见 [题集](week08_pdf_table_rag/cases.json)。

- [He 等，Deep Residual Learning for Image Recognition，CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf) · 第 5 页，网络结构表。
- [Ouyang 等，OmniDocBench，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Ouyang_OmniDocBench_Benchmarking_Diverse_PDF_Document_Parsing_with_Comprehensive_Annotations_CVPR_2025_paper.pdf) · 第 6–7 页，多层列头。
- [世纪瑞尔 2025 年第三季度报告，巨潮资讯](https://static.cninfo.com.cn/finalpage/2025-10-24/1224727113.PDF) · 第 8–10 页，跨页利润表和现金流量表。

## 09 · 给 GraphRAG 换个查询范围

按 600 tokens 窗口、100 重叠切成 20,000 块。首次建库估算混合检索 0.239998 美元、GraphRAG 49.382918 美元，首轮抽取与补抽合计占后者 79.5%。单问另算，Local 围绕实体取证，Global 分批读 1,200 份社区报告再汇总。两个倍率都以混合检索单问为分母。费用包括模型输入、输出和嵌入，不含存储和运维。

把每百万原文 tokens 扫描的报告数从 120 改成 30，可以观察费用变化。扫描范围缩小后，需要另外验证证据覆盖率。

```sh
python3 week09_graphrag_cost/replay.py --tokens 10000000 --scan-rate 30
```

脚本检查切块边界、补抽费用、汇总上限和各阶段分母。[GraphRAG 查询机制](https://github.com/microsoft/graphrag/tree/fdb7e3835badc483f50605db476d8636aeea7156/graphrag/query)可对照阅读。微软在 [LazyGraphRAG 实验](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/)中报告的 0.1% 是另一组索引费对比，不参与单问复算。

## 10 · 先选一遍工具，还是每轮重选？

默认每个工具定义 300 tokens，固定指令 1,536，首轮任务 512，历史每轮增加 256。每次检索额外计 128 个查询嵌入 tokens。以下均按一张工单调用模型 10 次估算，只计模型输入和查询嵌入，不含输出、目录建索引、工具执行或重试。

| 情景 | 固定全量 | 选 5 个复用 | 每轮换 5 个 |
| --- | ---: | ---: | ---: |
| 50 个工具，缓存全未命中 | 0.07280000 美元 | 0.01880256 美元 | 0.01882560 美元 |
| 10 个工具，首轮冷启动后复用相同前缀 | 0.01270400 美元 | 0.01085376 美元 | 0.01467840 美元 |

50 个全量与选一次复用分别累计 182K、47K 模型输入 tokens。换成 10 个工具，逐轮重选假设从首个工具开始就与上轮不同，命中量从固定全量的 40,320 降到 13,824 tokens。实际名单不变或工具延迟加载时，结果可能不同。缓存按前缀至少 1,024 tokens、以 128 为单位向下取整模拟。

用自己的目录规模、模型调用次数和定义长度替换默认值。脚本检查首轮零命中、缓存取整、候选数上限和两组费用方向。

```sh
python3 week10_mcp_tool_rag/replay.py --tools 50 --calls 10 --width 600
```

[Anthropic 的 58 工具案例](https://www.anthropic.com/research/advanced-tool-use)中，工具定义约占 55K tokens。这是另一套工具的定义长度，与本例十轮累计输入分开看。另见 [MCP 工具规范](https://modelcontextprotocol.io/specification/2025-11-25/server/tools) 和 [Prompt Caching](https://developers.openai.com/api/docs/guides/prompt-caching)。

## 许可

本仓原创代码与文档采用 [MIT](LICENSE)。仓内不分发原始 PDF、全文转写或模型权重。原件、[Marker](https://github.com/VikParuchuri/marker) 及其依赖和模型各自适用原有许可。
