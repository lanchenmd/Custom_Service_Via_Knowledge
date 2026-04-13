# 钢贸智能客服 RAG 系统

基于检索增强生成（RAG）技术的钢贸行业智能客服系统，为钢铁贸易公司提供智能问答服务。

## 项目概述

本系统通过自然语言处理技术，帮助客户快速获取钢材产品、价格、订单、物流等常见问题的解答。系统以"问题+回答"拼接的方式构建向量索引，结合语义相似度检索和 Claude 大语言模型，生成准确、专业的回复。

## 技术架构

```
┌─────────────────────────────────────────────────────────────┐
│                        前端 (static/)                        │
│                   HTML + CSS + JavaScript                    │
│               SSE 流式响应 / 即时聊天界面                     │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI 后端 (main.py)                   │
│                  CORS / 静态文件服务 / API 路由              │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   RAG Pipeline (rag/pipeline.py)             │
│         检索 → 构建 Prompt → 流式/同步 LLM 生成              │
└─────────────────────────────────────────────────────────────┘
              │                                   │
              ▼                                   ▼
┌─────────────────────────┐         ┌─────────────────────────┐
│      Retriever          │         │       ClaudeLLM         │
│    (rag/retriever.py)   │         │      (rag/llm.py)       │
│  相似度阈值过滤 (≥0.3)  │         │  OpenAI 兼容 API 调用    │
└─────────────────────────┘         │  流式 / 同步响应         │
              │                     └─────────────────────────┘
              ▼
┌─────────────────────────────────────────────────────────────┐
│                  VectorStore (rag/vector_store.py)           │
│                    ChromaDB 持久化向量库                      │
│                  cosine 相似度 / MD5 去重                     │
└─────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────┐
│          ChineseEmbeddingFunction (rag/embeddings.py)        │
│         shibing624/text2vec-base-chinese 嵌入式模型          │
└─────────────────────────────────────────────────────────────┘
```

## 技术栈

| 层级 | 技术 | 说明 |
|------|------|------|
| 后端框架 | FastAPI | Python 异步 Web 框架 |
| 向量数据库 | ChromaDB | 持久化向量存储 |
| Embedding | shibing624/text2vec-base-chinese | 中文语义嵌入模型（本地运行） |
| LLM | Claude claude-sonnet-4-5-20250929 | 通过 OpenAI 兼容 API 调用 |
| 前端 | 纯 HTML/CSS/JS | 无构建步骤，`static/` 目录 |
| 配置管理 | Pydantic BaseSettings | 从 `.env` 读取配置 |

## 核心模块

| 模块 | 路径 | 职责 |
|------|------|------|
| 配置管理 | `config.py` | 统一配置入口，读取 `.env` |
| 应用入口 | `main.py` | FastAPI 实例、生命周期管理、API 路由 |
| Embedding | `rag/embeddings.py` | ChromaDB EmbeddingFunction 协议实现 |
| 向量存储 | `rag/vector_store.py` | ChromaDB PersistentClient 封装，文档存取 |
| 检索器 | `rag/retriever.py` | 向量检索 + 相似度阈值过滤 |
| LLM 调用 | `rag/llm.py` | AsyncOpenAI 流式/同步响应封装 |
| RAG 编排 | `rag/pipeline.py` | 检索→构建 Prompt→生成完整流程 |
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

## 语料数据

- **来源**: `corpus/steel_faq.json`
- **规模**: 42 条钢贸行业 FAQ，8 个分类
- **分类**: 产品知识、价格报价、订单交货、付款发票、质量标准、售后退换、物流运输、行业常识

## 关键设计

- **Q&A 拼接**: 文档以 `"问题：xxx\n回答：xxx"` 格式拼接后 embedding，提升召回率
- **SSE 流式**: 前端通过 `fetch + ReadableStream` 解析 SSE 事件，逐 token 渲染
- **单轮问答**: 每次请求独立检索，无多轮对话上下文
- **相似度阈值**: 默认 0.3，低于阈值认为无相关答案，走兜底 Prompt
- **去重机制**: 使用 MD5(question) 作为文档 ID，支持幂等 upsert
- **cosine 距离**: ChromaDB 配置 `hnsw:space: "cosine"`，距离转相似度 `similarity = 1 - distance`

## 运行方式

```bash
# 前台运行（开发调试）
source /Users/chenlan/myenv/bin/activate
TOKENIZERS_PARALLELISM=false python main.py
# 访问 http://localhost:8000

# 后台运行（nohup）
mkdir -p logs
nohup /Users/chenlan/myenv/bin/python3 main.py > logs/server.log 2>&1 &

# 停止服务（reload=True 会产生 2 个进程，需全部杀掉）
lsof -ti:8000 | xargs kill -9
```

## 环境变量 (.env)

```env
LLM_API_KEY=your-api-key
LLM_API_BASE=https://api.tu-zi.com/v1
LLM_MODEL=claude-sonnet-4-5-20250929
EMBEDDING_MODEL_NAME=shibing624/text2vec-base-chinese
CHROMA_PERSIST_DIR=./chroma_data
CHROMA_COLLECTION_NAME=steel_faq
SIMILARITY_THRESHOLD=0.3
MAX_CONTEXT_LENGTH=4000
TOP_K=5
```

## 当前状态

- 功能完整，运行正常
- 42 条语料已入库，向量检索正常
- Claude LLM 调用正常（通过 OpenAI 兼容 API）
- 前端聊天界面完整，支持流式输出和来源展示
- 相似度阈值过滤机制正常
- 支持语料热重载（无需重启服务）

## 项目文件结构

```
Custom_Service_Via_Knowledge/
├── main.py                        # FastAPI 入口 + API 路由
├── config.py                      # Pydantic BaseSettings 配置
├── requirements.txt               # Python 依赖
├── .env                           # 环境变量（需手动创建）
├── .env.example                   # 环境变量模板
├── corpus/
│   ├── steel_faq.json             # 42条钢贸FAQ语料（8个分类）
│   └── loader.py                  # 语料加载入库
├── rag/
│   ├── embeddings.py              # ChineseEmbeddingFunction
│   ├── vector_store.py            # VectorStore (ChromaDB 封装)
│   ├── retriever.py               # Retriever (检索 + 阈值过滤)
│   ├── llm.py                     # ClaudeLLM (流式/同步)
│   └── pipeline.py                # RAGPipeline (编排)
├── static/
│   ├── index.html                 # 聊天界面
│   ├── style.css                  # 样式 (Primary #0A84B4)
│   └── script.js                  # 聊天逻辑 + SSE 流式处理
├── chroma_data/                   # ChromaDB 持久化数据
├── logs/                          # 服务日志 (nohup 模式)
├── README.md                      # 本文件
├── CLAUDE.md                      # 项目指令（供 AI 使用）
└── 产品说明与操作规范.md            # 产品手册（用户/运维）
```

## 改进建议

### 功能增强

1. **多轮对话上下文**: 当前为单轮问答，可引入对话历史，实现多轮对话（需要额外维护 session 或在请求中传递历史消息）
2. **意图识别 + 路由**: 在检索前先判断用户意图（如：咨询价格 / 查询订单 / 投诉处理），分流到不同处理流程
3. **追问建议**: 模型回复后，主动推荐用户可能想问的跟进问题
4. **敏感信息过滤**: 对包含电话号码、地址等信息的回答进行脱敏处理
5. **模型能力切换**: 支持在多个模型间切换（如 Claude 3.5 Sonnet / Haiku），按场景选择性价比

### 技术优化

1. **Embedding 模型调优**: 当前使用通用中文模型，可用钢贸行业语料微调，提升特定术语召回率
2. **重排序 (Re-ranking)**: 检索出 top_k 后，用 cross-encoder 再排序，提高相关性
3. **缓存机制**: 对常见问题（相似度 > 0.9）的回答进行缓存，降低 LLM 调用成本
4. **异步批量入库**: 语料多时使用 `asyncio.gather` 并行 embedding 加速
5. **分词优化**: 某些专业术语（如"HRB400E"、"Q345B"）可能被错误切分，可考虑 jieba 用户词典补充
6. **监控告警**: 增加请求耗时、Token 消耗、错误率等指标监控

### 数据层面

1. **扩充语料库**: 42 条 FAQ 覆盖面有限，可逐步补充更多产品类别、更多业务场景
2. **FAQ 分类体系**: 引入层级分类，支持按分类检索/过滤
3. **工单数据挖掘**: 分析真实用户问题，持续补充高频问答

### 工程化

1. **Docker 部署**: 编写 Dockerfile 和 docker-compose，一键部署
2. **单元测试**: 为 RAG Pipeline、Retriever、VectorStore 等核心模块补充 pytest 测试
3. **API 文档**: 利用 FastAPI 自动生成 OpenAPI/Swagger 文档
4. **日志结构化**: 将现有 `logging.info` 升级为 JSON 格式日志，便于日志分析
5. **配置中心**: 支持运行时动态调整相似度阈值、top_k 等参数，无需重启服务