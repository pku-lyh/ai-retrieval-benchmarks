# AI Retrieval Benchmarks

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

### 原件与许可

共 31 页。题目、页码、行列和目标值见 [题集](week08_pdf_table_rag/cases.json)。

- [He 等，Deep Residual Learning for Image Recognition，CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf) · 第 5 页，网络结构表。
- [Ouyang 等，OmniDocBench，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Ouyang_OmniDocBench_Benchmarking_Diverse_PDF_Document_Parsing_with_Comprehensive_Annotations_CVPR_2025_paper.pdf) · 第 6–7 页，多层列头。
- [世纪瑞尔 2025 年第三季度报告，巨潮资讯](https://static.cninfo.com.cn/finalpage/2025-10-24/1224727113.PDF) · 第 8–10 页，跨页利润表和现金流量表。

本仓原创代码与文档采用 [MIT](LICENSE)。仓内不分发原始 PDF、全文转写或模型权重。原件、[Marker](https://github.com/VikParuchuri/marker) 及其依赖和模型各自适用原有许可。
