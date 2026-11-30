# RAG 学习路线

这个项目刻意把步骤拆开，先观察每一步的输入和输出，再考虑换模型或调整策略。

## 1. 摄取与切分

从 `ingestion.py` 看解析器如何把不同文件格式统一成带页码的文本页，再看 `chunking.py` 如何把段落合并为有重叠的文本块。比较 `CHUNK_SIZE` 与 `CHUNK_OVERLAP` 对来源上下文和索引规模的影响。DOCX 的常见解析库不保留可靠页码，因此它只记录文件名。

在工作台左侧“切分实验”中，选择段落感知、固定长度或 Markdown 标题策略，调整片段长度与重叠后选择同一份文件比较预览。预览不写入知识库，也不改变上传时的索引切分配置；Markdown 标题策略的重叠只发生在同一节内。

## 2. 词法检索：BM25

`retrieval.py` 的 `BM25Retriever` 为每个文本块分词并建立 BM25 索引。分词使用 jieba；BM25 得分适合查看关键词命中，但不等同于语义相似度。可以用同义改写问题测试词面检索的边界。

## 3. 语义检索：向量

`providers.py` 的 embedding 适配器把文本转换成向量；`storage.py` 把向量交给 Chroma，以 cosine distance 返回候选。SQLite 保存原文和稳定 chunk ID，便于恢复 BM25、显示来源和排查结果。

更改 embedding 模型会改变向量空间。服务用 provider/model 指纹识别配置变化，并要求重建索引，避免把新查询向量与旧文档向量混用。

## 4. 排名融合：RRF

`reciprocal_rank_fusion` 不直接比较 BM25 分数与 cosine distance，而是按各自名次加权融合，默认常数为 60。打开 `include_debug`，检查结果中 BM25 排名、向量排名和 RRF 分数。通过停用或启用某一检索路观察候选变化。

## 5. 重排与回答

重排器读取“问题 + 候选文本”并产生可比较分数，将融合后的候选重新排序。实现支持 CrossEncoder、Cohere API，也可通过 `none` 保留 RRF 排序。最终上下文带有文件名和 PDF 页码，再传入生成模型。来源文本随回答返回，方便人工核对。

## 6. 离线评估

运行 `python scripts/evaluate.py`，脚本基于示例问答计算 Precision@3、Recall@3、nDCG@3、Hit Rate@3 与 MRR，并比较 BM25、向量检索、RRF 和当前配置的重排器。Precision 看前三条中相关片段的占比；Recall 看全部标注相关片段被找回的比例；nDCG 兼顾多个相关片段及其排序；Hit Rate 看是否命中，MRR 看首个正确结果的位置。无答案问题单独计数，不参与这些检索指标的均值。评估集是少量合成教学问题，结果用于演示方法差异，不代表通用性能结论。运行需要可用的 embedding 服务。

查询开启 `include_debug` 后，`timings_ms` 返回 BM25、向量（包含问题 embedding）、RRF、重排、生成及总耗时，`candidate_counts` 返回每一步候选数和最终引用数。可用工作台右侧统计面板定位主要耗时环节。

## 进一步实验

- 改变切分大小，观察命中率与上下文长度。
- 对比 BM25、向量、RRF 和重排的评估结果。
- 加入更困难的问法、近似文档和无答案问题。
- 记录延迟与 token 用量，并比较本地和云端模型的成本。
- 尝试调整 `RETRIEVAL_CANDIDATES` 与 `DEFAULT_TOP_K`，每次只改变一个参数。
