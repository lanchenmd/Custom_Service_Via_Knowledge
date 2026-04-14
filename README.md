# 钢贸智能客服 RAG 系统

基于检索增强生成（RAG）技术的钢贸行业智能客服系统，为钢铁贸易公司提供智能问答服务。

## 项目概述

本系统通过自然语言处理技术，帮助客户快速获取钢材产品、价格、订单、物流等常见问题的解答。系统以"问题+回答"拼接的方式构建向量索引，结合语义相似度检索和 Claude 大语言模型，生成准确、专业的回复。

## 技术架构

```
┌─────────────────────────────────────────────────────────────┐
│ 前端 (static/)                                              │
│ HTML + CSS + JavaScript                                     │
│ SSE 流式响应 / 多轮对话 / 即时聊天界面                       │
└─────────────────────────────────────────────────────────────┘
│
▼ HTTP/WebSocket
┌─────────────────────────────────────────────────────────────┐
│ FastAPI 后端 (main.py)                                      │
│ CORS / 静态文件服务 / API 路由 / 配置管理 / 意图识别          │
└─────────────────────────────────────────────────────────────┘
│
▼ Intent Routing
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│    RAG       │  │   转人工     │  │    闲聊      │
└──────────────┘  └──────────────┘  └──────────────┘
│
▼
┌─────────────────────────────────────────────────────────────┐
│ RAG Pipeline (rag/pipeline.py)                              │
│ 检索 → 重排序 → 构建 Prompt → 流式/同步 LLM 生成            │
│ 敏感过滤 / 追问建议 / 缓存                                   │
└─────────────────────────────────────────────────────────────┘
│                       │
▼                       ▼
┌─────────────────────────┐  ┌─────────────────────────┐
│      Retriever          │  │       ClaudeLLM         │
│ (rag/retriever.py)      │  │ (rag/llm.py)            │
│ 相似度阈值过滤 (≥0.3)    │  │ AsyncOpenAI 流式/同步   │
│ BAAI/bge-reranker-base  │  │ 模型切换 (主力/轻量)    │
└─────────────────────────┘  └─────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────┐
│ VectorStore (rag/vector_store.py)                           │
│ ChromaDB 持久化向量库                                       │
│ cosine 相似度 / MD5 去重                                    │
└─────────────────────────────────────────────────────────────┘
│
▼
┌─────────────────────────────────────────────────────────────┐
│ ChineseEmbeddingFunction (rag/embeddings.py)                │
│ shibing624/text2vec-base-chinese 嵌入式模型                 │
└─────────────────────────────────────────────────────────────┘
```

## 技术栈

| 层级 | 技术 | 说明 |
|------|------|------|
| 后端框架 | FastAPI | Python 异步 Web 框架 |
| 向量数据库 | ChromaDB | 持久化向量存储 |
| Embedding | shibing624/text2vec-base-chinese | 中文语义嵌入模型（本地运行） |
| LLM | Claude claude-sonnet-4-5-20250929 | 通过 OpenAI 兼容 API 调用 |
| 重排序 | BAAI/bge-reranker-base | 向量检索后二次排序 |
| 前端 | 纯 HTML/CSS/JS | 无构建步骤，`static/` 目录 |
| 配置管理 | Pydantic BaseSettings | 从 `.env` 读取配置 |
| 日志 | python-json-logger | JSON 格式结构化日志 |
| 测试 | pytest | 43 个单元测试用例 |
| 部署 | Docker + docker-compose | 一键启动 |

## 核心模块

| 模块 | 路径 | 职责 |
|------|------|------|
| 配置管理 | `config.py` | 统一配置入口，读取 `.env` |
| 应用入口 | `main.py` | FastAPI 实例、生命周期管理、API 路由 |
| Embedding | `rag/embeddings.py` | ChromaDB EmbeddingFunction 协议实现 |
| 向量存储 | `rag/vector_store.py` | ChromaDB PersistentClient 封装，文档存取 |
| 检索器 | `rag/retriever.py` | 向量检索 + 相似度阈值过滤 + 重排序 |
| LLM 调用 | `rag/llm.py` | AsyncOpenAI 流式/同步响应封装，模型切换 |
| RAG 编排 | `rag/pipeline.py` | 检索→构建 Prompt→生成完整流程 |
| 意图识别 | `rag/intent.py` | 关键词+LLM 分类，分流 RAG/转人工/闲聊 |
| 敏感过滤 | `rag/filter.py` | 手机号、邮箱、身份证脱敏 |
| 缓存 | `rag/cache.py` | ResponseCache，TTL 1小时 |
| 重排序 | `rag/reranker.py` | BAAI/bge-reranker-base 二次排序 |
| 配置管理 | `rag/config_manager.py` | 运行时配置更新 |
| 日志 | `rag/logging_config.py` | JSON 格式结构化日志 |
| 语料管理 | `corpus/loader.py` | JSON 语料加载入库 |

## API 接口

| 方法 | 路径 | 功能 |
|------|------|------|
| `POST` | `/api/chat` | **主接口** — 流式 SSE 聊天 |
| `POST` | `/api/chat/sync` | 同步聊天（备用） |
| `GET` | `/api/health` | 健康检查 |
| `GET` | `/api/corpus/stats` | 语料库统计（文档数、分类分布） |
| `POST` | `/api/corpus/reload` | 清空并重新加载语料 |
| `POST` | `/api/corpus/search` | 纯向量搜索（调试用） |
| `GET` | `/api/config` | 获取当前配置 |
| `PUT` | `/api/config/{key}` | 更新单个配置项 |
| `PATCH` | `/api/config` | 批量更新配置 |
| `GET` | `/api/cache/stats` | 缓存统计（命中率、容量） |
| `DELETE` | `/api/cache` | 清空缓存 |

## 语料数据

- **来源**: `corpus/steel_faq.json`
- **规模**: 93 条钢贸行业 FAQ，8 个分类
- **分类**: 产品知识、价格报价、订单交货、付款发票、质量标准、售后退换、物流运输、行业常识

## 关键设计

- **Q&A 拼接**: 文档以 `"问题：xxx\n回答：xxx"` 格式拼接后 embedding，提升召回率
- **SSE 流式**: 前端通过 `fetch + ReadableStream` 解析 SSE 事件，逐 token 渲染
- **多轮对话**: 前端维护历史消息，请求时传递 history 字段
- **意图识别**: 关键词+LLM 分类，分流到 RAG/转人工/闲聊三种处理路径
- **相似度阈值**: 默认 0.3，低于阈值认为无相关答案，走兜底 Prompt
- **重排序**: BAAI/bge-reranker-base 对初检结果二次排序，可通过 `ENABLE_RERANK` 配置开关
- **去重机制**: 使用 MD5(question) 作为文档 ID，支持幂等 upsert
- **cosine 距离**: ChromaDB 配置 `hnsw:space: "cosine"`，距离转相似度 `similarity = 1 - distance`
- **敏感信息过滤**: 手机号、座机、邮箱、身份证实时脱敏
- **模型切换**: 支持配置主力模型（完整能力）和轻量模型（快速响应），按意图选择
- **缓存**: ResponseCache 基于 MD5(question) 缓存响应，TTL 1小时

## 运行方式

```bash
# 前台运行（开发调试）
source /Users/chenlan/myenv/bin/activate
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python main.py
# 访问 http://localhost:8000

# 后台运行（nohup）
mkdir -p logs
nohup /Users/chenlan/myenv/bin/python3 main.py > logs/server.log 2>&1 &

# 停止服务（reload=True 会产生 2 个进程，需全部杀掉）
lsof -ti:8000 | xargs kill -9

# Docker 部署
docker-compose up -d
# 访问 http://localhost:8000

# 运行测试
cd /Users/chenlan/Desktop/Custom_Service_Via_Knowledge
python -m pytest tests/ -v
```

## 环境变量 (.env)

```env
LLM_API_KEY=your-api-key
LLM_API_BASE=https://api.tu-zi.com/v1
LLM_MODEL=claude-sonnet-4-5-20250929
LLM_LIGHT_MODEL=claude-haiku-4-20250501
EMBEDDING_MODEL_NAME=shibing624/text2vec-base-chinese
CHROMA_PERSIST_DIR=./chroma_data
CHROMA_COLLECTION_NAME=steel_faq
SIMILARITY_THRESHOLD=0.3
MAX_CONTEXT_LENGTH=4000
TOP_K=5
ENABLE_RERANK=true
ENABLE_CACHE=true
HOST=0.0.0.0
PORT=8000
```

## 当前状态

- 功能完整，运行正常
- 93 条语料已入库，向量检索正常
- Claude LLM 调用正常（通过 OpenAI 兼容 API）
- 前端聊天界面完整，支持流式输出、来源展示、多轮对话
- 相似度阈值过滤机制正常
- 重排序功能正常（可通过配置开关）
- 缓存机制正常
- 意图识别与分流正常
- 敏感信息过滤正常
- 支持语料热重载（无需重启服务）
- 43 个单元测试全部通过
- Docker 部署正常

## 项目文件结构

```
Custom_Service_Via_Knowledge/
├── main.py                        # FastAPI 入口 + API 路由
├── config.py                      # Pydantic BaseSettings 配置
├── requirements.txt               # Python 依赖
├── Dockerfile                     # Docker 镜像构建
├── docker-compose.yml             # 容器编排
├── pytest.ini                     # pytest 配置
├── .env                           # 环境变量（需手动创建）
├── .env.example                   # 环境变量模板
├── corpus/
│   ├── steel_faq.json             # 93条钢贸FAQ语料（8个分类）
│   └── loader.py                  # 语料加载入库
├── rag/
│   ├── embeddings.py              # ChineseEmbeddingFunction
│   ├── vector_store.py            # VectorStore (ChromaDB 封装)
│   ├── retriever.py               # Retriever (检索 + 阈值过滤 + 重排序)
│   ├── llm.py                     # ClaudeLLM (流式/同步 + 模型切换)
│   ├── pipeline.py                # RAGPipeline (编排)
│   ├── filter.py                  # 敏感信息过滤
│   ├── intent.py                  # 意图识别 (关键词+LLM分类)
│   ├── cache.py                   # ResponseCache (TTL 1小时)
│   ├── reranker.py                # BAAI/bge-reranker-base 重排序
│   ├── config_manager.py          # 运行时配置管理
│   └── logging_config.py          # JSON格式日志
├── static/
│   ├── index.html                 # 聊天界面
│   ├── style.css                  # 样式 (Primary #0A84B4)
│   └── script.js                  # 聊天逻辑 + SSE 流式处理 + 多轮上下文
├── tests/                         # pytest 单元测试
│   ├── conftest.py
│   ├── test_cache.py
│   ├── test_filter.py
│   ├── test_intent.py
│   ├── test_pipeline.py
│   └── test_retriever.py
├── chroma_data/                   # ChromaDB 持久化数据
├── logs/                          # 服务日志 (nohup 模式)
├── README.md                      # 本文件
├── CLAUDE.md                      # 项目指令（供 AI 使用）
└── 产品说明与操作规范.md            # 产品手册（用户/运维）
```

## 改进建议

### 已完成

1. ~~**多轮对话上下文**~~: ✅ 前端维护历史，请求时传递 history 字段
2. ~~**意图识别 + 路由**~~: ✅ 基于关键词+LLM分类，分流到 RAG/转人工/闲聊
3. ~~**追问建议**~~: ✅ System prompt 引导模型生成 3 个追问建议
4. ~~**敏感信息过滤**~~: ✅ 手机号、座机、邮箱、身份证脱敏
5. ~~**模型能力切换**~~: ✅ 支持配置主力/轻量模型，按意图选择
6. ~~**重排序 (Re-ranking)**~~: ✅ BAAI/bge-reranker-base，可通过 ENABLE_RERANK 配置开关
7. ~~**缓存机制**~~: ✅ ResponseCache，TTL 1小时，自动去重
8. ~~**Docker 部署**~~: ✅ Dockerfile + docker-compose 一键启动
9. ~~**单元测试**~~: ✅ 43 个测试用例，全部通过
10. ~~**日志结构化**~~: ✅ JSON格式日志，含 request_id、latency_ms、event 字段
11. ~~**配置中心**~~: ✅ /api/config/* 系列 API 支持运行时调整

### 待优化

1. **Embedding 模型调优**: 当前使用通用中文模型，可用钢贸行业语料微调，提升特定术语召回率
2. **异步批量入库**: 语料多时使用 `asyncio.gather` 并行 embedding 加速
3. **分词优化**: 某些专业术语（如"HRB400E"、"Q345B"）可能被错误切分，可考虑 jieba 用户词典补充
4. **监控告警**: 增加请求耗时、Token 消耗、错误率等指标监控
5. **扩充语料库**: 93 条 FAQ 覆盖面有限，可逐步补充更多产品类别、更多业务场景