# RAG Learning Project

一个从基础检索到混合检索的中文 RAG 学习项目。核心流程用普通 Python 组件实现，便于按数据流逐步阅读：文档解析 → 文本切分 → embedding → BM25 与向量召回 → RRF 融合 → 可选重排 → 带来源的回答。

项目面向本机学习，默认通过 Ollama 运行生成和向量模型。问答生成、embedding 和重排都可以分别切换到云端服务。服务只监听本机地址；请不要把含有私人资料或 API 密钥的 `.env`、上传文件或本地索引提交到 GitHub。

## 快速开始（Windows PowerShell）

需要 Python 3.11 或 3.12、Git；默认模型路线还需要安装 [Ollama](https://ollama.com/download)。在项目目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
Copy-Item .env.example .env
ollama pull qwen2.5:3b
ollama pull bge-m3
uvicorn main:app --reload
```

Ollama 应保持运行。服务默认在 `http://127.0.0.1:8000` 启动；Swagger 交互文档见 `http://127.0.0.1:8000/docs`。`bge-m3` 是多语言 embedding 模型，适合中文示例。若机器资源有限，可在 `.env` 里换成其他本机可用模型。

上传后即可在 Swagger 中调用 `POST /api/v1/query`。也可以用 PowerShell：

```powershell
curl.exe -F "file=@data/examples/rag_intro.md" http://127.0.0.1:8000/api/v1/documents
curl.exe -H "Content-Type: application/json" -d '{"question":"RAG 的两个主要阶段是什么？","include_debug":true}' http://127.0.0.1:8000/api/v1/query
```

## API

| 方法与路径 | 用途 |
| --- | --- |
| `GET /health` | 服务、文档数、文本块数和向量数；embedding 配置变化时提示需要重建 |
| `POST /api/v1/documents` | 上传 TXT、Markdown、PDF 或 DOCX，解析并建立索引 |
| `POST /api/v1/chunk-preview` | 预览段落、固定长度或 Markdown 标题切分，不写入知识库；查询参数 `strategy`、`max_chars`（80–4000）、`overlap`（非负且小于长度） |
| `GET /api/v1/documents` | 列出已摄取文档 |
| `DELETE /api/v1/documents/{document_id}` | 删除文档、文本块、向量和上传副本 |
| `POST /api/v1/query` | 检索并回答；`top_k` 可选，`include_debug` 返回排名信息 |
| `POST /api/v1/index/rebuild` | embedding 提供方或模型改变后，按当前配置重嵌入所有已保存文本块 |

查询请求示例：`{"question":"如何评估检索效果？","top_k":5,"include_debug":true}`。回答会返回来源文件、可用的 PDF 页码和对应文本块。知识库为空时会提示没有找到相关资料；模型提示词也要求在证据不足时直说。

## 模型配置

复制 `.env.example` 后，按需分别设置问答生成、embedding 和重排提供方。改 `.env` 后重启服务。

| 环节 | 配置 | 选项 |
| --- | --- | --- |
| 回答生成 | `GENERATION_PROVIDER` | `ollama`、`openai` |
| 向量 embedding | `EMBEDDING_PROVIDER` | `ollama`、`openai` |
| 重排 | `RERANK_PROVIDER` | `none`、`cross_encoder`、`cohere` |

云端兼容服务应提供 OpenAI 风格 `/chat/completions` 与 `/embeddings` 路由。设置 `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`OPENAI_GENERATION_MODEL`、`OPENAI_EMBEDDING_MODEL`。生成和 embedding 可以独立切换；`openai` 名称表示 OpenAI API 格式，不限定服务供应商。

选择 `cross_encoder` 时先安装较大的本地模型依赖：

```powershell
pip install -e ".[dev,local-reranker]"
```

首次使用会从 Hugging Face 下载 `RERANK_MODEL`。也可设 `RERANK_PROVIDER=cohere` 并填写 `COHERE_API_KEY`；这会向 Cohere 发送问题和候选文本。学习 BM25 与 RRF 时可保留 `none`，减少首次安装和模型准备时间。

当 embedding 提供方或模型改变后，服务会拒绝使用旧向量并返回 HTTP 409。确认模型配置正确、embedding API 可用后，调用 `POST /api/v1/index/rebuild`。此操作会重新生成所有已保存文本块的向量。

## 学习路线

参照 [`docs/learning-path.md`](docs/learning-path.md)，从切分、BM25、向量召回、RRF、重排和评估逐步观察结果。建议打开查询的 `include_debug`，比较不同阶段对候选排序的影响。

## 前端工作台

项目包含 React + TypeScript 单页工作台。先在一个 PowerShell 窗口按上面的步骤启动 FastAPI；再打开第二个窗口：

```powershell
cd frontend
npm ci
npm run dev
```

打开 Vite 显示的本机地址。开发服务器默认把 `/api` 与 `/health` 请求代理到 `http://127.0.0.1:8000`；后端若在其他地址，设置 `frontend/.env.local` 中的 `VITE_BACKEND_URL`。若前端和后端分别直接访问，设置 `VITE_API_BASE_URL` 为 API 地址，并在根目录 `.env` 的 `CORS_ORIGINS` 中加入前端 origin。正式部署时建议通过同源反向代理托管前端与 API。

工作台左侧管理知识文件，中间进行问答并展开来源片段，右侧查看 BM25、向量召回、RRF 和重排阶段的候选及分数。阶段候选调试只在查询请求 `include_debug=true` 时返回；用户界面当前会为学习展示该调试数据。手机与平板可通过“资料 / 问答 / 检索链路”面板切换查看。

前端检查：

```powershell
cd frontend
npm test
npm run build
```

示例资料均为虚构教学内容。评估脚本会使用配置的 embedding 模型，比较 BM25、向量检索、RRF 和当前配置的重排器：

```powershell
python scripts/evaluate.py
```

需启动 Ollama 并安装 embedding 模型，或配置可用的 OpenAI 兼容 embedding 服务。切换 `RERANK_PROVIDER` 可对比无重排、CrossEncoder 和 Cohere。评估集包含多片段相关性标注与无答案问题，输出 P@3、R@3、nDCG@3、Hit@3 和 MRR；无答案问题单独计数，不参与检索指标均值。这些合成教学数据不能代表生产效果。

左侧切分实验可调整片段长度和重叠字符，预览文件的前三个片段。右侧查询统计展示各阶段耗时、候选数与最终引用数；顶部候选数按片段 ID 去重，避免重复累计各阶段的同一片段。

## 开发与测试

```powershell
pytest
```

测试使用假 embedding、生成器和向量库，不需要运行 Ollama、云端 API 或下载模型。生产持久层仍使用 Chroma 和 SQLite。

## 数据与安全边界

- 默认上传上限 20 MiB，可通过 `MAX_UPLOAD_BYTES` 调整；文件名只用于显示，磁盘文件名由服务随机生成。
- SQLite、Chroma 索引和上传副本位于 `DATA_DIR`（默认为 `./data`），不纳入 Git。
- 本服务没有认证，只应绑定本机回环地址，不要直接暴露到公网。
- 请只上传你有权处理的资料；本地模型内容不会离开本机，选择云端提供方时问题、资料片段或 embedding 会发往相应服务。

## GitHub

仓库可公开发布，许可证为 MIT。首次发布前确认 `.env`、真实个人资料和本地 `data/` 未加入暂存区。不要把 API key 写入 README、代码、提交信息或示例数据。
