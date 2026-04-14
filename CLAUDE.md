# 钢贸智能客服 RAG 系统 — 项目指令

## 项目概述

基于 RAG（检索增强生成）的钢贸行业智能客服系统。Python 3.11 + FastAPI 后端，纯 HTML/CSS/JS 前端，ChromaDB 向量库 + Claude LLM。

## 技术栈

- **后端**: Python 3.11 + FastAPI
- **向量库**: ChromaDB (持久化 `./chroma_data/`)
- **Embedding**: `shibing624/text2vec-base-chinese` (sentence-transformers, 本地运行)
- **LLM**: Claude claude-sonnet-4-5-20250929 (OpenAI 兼容 API, 通过 `https://api.tu-zi.com/v1`)
- **前端**: 纯 HTML/CSS/JS (`static/` 目录, 无构建步骤)
- **测试**: pytest (43 个测试用例)
- **部署**: Docker + docker-compose

## 项目结构

```
Custom_Service_Via_Knowledge/
├── main.py                        # FastAPI 入口 + API 路由
├── config.py                      # Pydantic BaseSettings 配置 (读 .env)
├── requirements.txt               # Python 依赖
├── .env                           # 环境变量 (LLM_API_KEY 等)
├── .env.example                   # 环境变量模板
├── Dockerfile                     # Docker 镜像构建
├── docker-compose.yml             # 容器编排
├── pytest.ini                     # pytest 配置
├── corpus/
│   ├── steel_faq.json             # 93条钢贸FAQ语料 (8个分类)
│   └── loader.py                  # 语料加载入库
├── rag/
│   ├── embeddings.py              # ChineseEmbeddingFunction (ChromaDB EmbeddingFunction 协议)
│   ├── vector_store.py            # VectorStore (ChromaDB PersistentClient 封装)
│   ├── retriever.py               # Retriever (查询 + 相似度阈值过滤)
│   ├── llm.py                     # ClaudeLLM (AsyncOpenAI, 支持流式/同步)
│   ├── pipeline.py                # RAGPipeline (检索→构建Prompt→生成)
│   ├── filter.py                  # 敏感信息过滤 (手机号/邮箱/身份证脱敏)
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
├── README.md                      # 项目说明文档
└── 产品说明与操作规范.md            # 产品手册（用户/运维）
```

## API 接口

| 方法 | 路径 | 功能 |
|------|------|------|
| POST | `/api/chat` | 流式 SSE 聊天 (主接口) |
| POST | `/api/chat/sync` | 同步聊天 (备用) |
| GET | `/api/health` | 健康检查 |
| GET | `/api/corpus/stats` | 语料统计 |
| POST | `/api/corpus/reload` | 重载语料 |
| POST | `/api/corpus/search` | 纯向量搜索 (调试用) |
| GET | `/api/config` | 获取当前配置 |
| PUT | `/api/config/{key}` | 更新配置项 |
| GET | `/api/cache/stats` | 缓存统计 |

## 已实现功能

- **多轮对话上下文**: 前端维护历史，请求时传递 history 字段
- **意图识别 + 路由**: 基于关键词+LLM分类，分流到 RAG/转人工/闲聊
- **追问建议**: System prompt 引导模型生成 3 个追问建议
- **敏感信息过滤**: 手机号、座机、邮箱、身份证脱敏
- **模型能力切换**: 支持配置主力/轻量模型，按意图选择
- **重排序 (Re-ranking)**: BAAI/bge-reranker-base，可通过 ENABLE_RERANK 配置开关
- **缓存机制**: ResponseCache，TTL 1小时，自动去重
- **JSON结构化日志**: 含 request_id、latency_ms、event 字段
- **运行时配置**: /api/config/* 系列 API 支持运行时调整
- **Docker 部署**: Dockerfile + docker-compose 一键启动

## 运行方式

```bash
# 前台运行（开发调试）
source /Users/chenlan/myenv/bin/activate
TOKENIZERS_PARALLELISM=false python main.py
# 访问 http://localhost:8000

# 后台运行（nohup）— 必须用 python3 完整路径
mkdir -p logs
nohup /Users/chenlan/myenv/bin/python3 main.py > logs/server.log 2>&1 &

# 停止服务（reload=True 会产生 2 个进程，需全部杀掉）
lsof -ti:8000 | xargs kill -9

# Docker 部署
docker-compose up -d
```

## 注意事项

- myenv 中 `python` 是断链符号链接（指向已卸载的 python3.13），必须用 `python3` 或 `python3.11`
- `reload=True` 模式下 uvicorn 创建两个进程（reloader + worker），停止时需杀掉所有占用 8000 端口的进程
- `HOST=0.0.0.0` 表示监听所有网络接口，局域网设备也可访问

## 关键设计

- **Embed Q+A 拼接**: 文档以"问题+回答"拼接后 embed，提升召回率
- **SSE 流式输出**: fetch + ReadableStream 解析 (非 EventSource，因需 POST)
- **单轮问答**: 每次请求独立，无多轮对话上下文
- **cosine 相似度**: ChromaDB 使用 cosine 距离，阈值默认 0.3 (配置项 SIMILARITY_THRESHOLD)
- **MD5 去重**: 使用 MD5(question) 作为文档 ID，支持幂等 upsert

## 配色

沿用钢贸 CRM 设计系统：Primary `#0A84B4`, Background `#F7F8FA`

## 当前状态

- 全部功能正常运行
- 向量搜索正常 (93条语料已入库)
- LLM 调用正常 (通过 OpenAI 兼容 API)
- 前端聊天界面就绪 (http://localhost:8000)
- 语料支持热重载（调用 `/api/corpus/reload` 即可更新知识库）
- 43 个单元测试全部通过

## 改进方向（供参考）

- Embedding 模型微调（钢贸行业语料）
- 异步批量入库
- 分词优化（jieba 用户词典补充 HRB400E、Q345B 等专业术语）
- 监控告警（请求耗时、Token 消耗、错误率）
