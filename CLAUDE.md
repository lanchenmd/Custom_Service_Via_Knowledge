# 钢贸智能客服 RAG 系统

基于 RAG（检索增强生成）的钢贸行业智能客服系统。

## 技术栈

- **后端**: Python 3.11 + FastAPI
- **向量库**: ChromaDB (嵌入式, 持久化到 `./chroma_data/`)
- **Embedding**: `shibing624/text2vec-base-chinese` (sentence-transformers, 本地运行)
- **LLM**: Claude claude-sonnet-4-5-20250929 (OpenAI 兼容 API, 通过 `https://api.tu-zi.com/v1`)
- **前端**: 纯 HTML/CSS/JS (无构建步骤, `static/` 目录)

## 项目结构

```
Custom_Service_Via_Knowledge/
├── config.py                 # Pydantic BaseSettings 配置 (读 .env)
├── main.py                   # FastAPI 入口 + API 路由
├── rag/
│   ├── embeddings.py         # ChineseEmbeddingFunction (ChromaDB EmbeddingFunction 协议)
│   ├── vector_store.py       # VectorStore (ChromaDB PersistentClient 封装)
│   ├── retriever.py          # Retriever (查询 + 相似度阈值过滤)
│   ├── llm.py                # ClaudeLLM (AsyncOpenAI, 支持流式/同步, OpenAI兼容API)
│   └── pipeline.py           # RAGPipeline (检索→构建Prompt→生成)
├── corpus/
│   ├── steel_faq.json        # 42条钢贸FAQ语料 (8个分类)
│   └── loader.py             # 语料加载入库
├── static/
│   ├── index.html            # 聊天界面
│   ├── style.css             # 样式 (Primary #0A84B4)
│   └── script.js             # 聊天逻辑 + SSE 流式处理
├── .env                      # 环境变量 (LLM_API_KEY, LLM_API_BASE, LLM_MODEL)
├── .env.example              # 环境变量模板
├── requirements.txt          # Python 依赖
├── 产品说明与操作规范.md       # 产品文档与操作手册
└── logs/                     # 服务日志 (nohup 模式)
```

## API 接口

| 方法 | 路径 | 功能 |
|------|------|------|
| POST | `/api/chat` | 流式 SSE 聊天 (主接口) |
| POST | `/api/chat/sync` | 同步聊天 (备用) |
| GET  | `/api/health` | 健康检查 |
| GET  | `/api/corpus/stats` | 语料统计 |
| POST | `/api/corpus/reload` | 重载语料 |
| POST | `/api/corpus/search` | 纯向量搜索 (调试用) |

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
```

### 注意事项
- myenv 中 `python` 是断链符号链接（指向已卸载的 python3.13），必须用 `python3` 或 `python3.11`
- `reload=True` 模式下 uvicorn 创建两个进程（reloader + worker），停止时需杀掉所有占用 8000 端口的进程
- `HOST=0.0.0.0` 表示监听所有网络接口，局域网设备也可访问

## 关键设计

- **Embed Q+A 拼接**: 文档以"问题+回答"拼接后 embed，提升召回率
- **SSE 流式输出**: fetch + ReadableStream 解析 (非 EventSource，因需 POST)
- **单轮问答**: 每次请求独立，无多轮对话上下文
- **cosine 相似度**: ChromaDB 使用 cosine 距离，阈值默认 0.3

## 配色

沿用钢贸 CRM 设计系统：Primary `#0A84B4`, Background `#F7F8FA`

## 当前状态

- 全部功能正常运行
- 向量搜索正常 (42条语料已入库)
- LLM 调用正常 (通过 OpenAI 兼容 API)
- 前端聊天界面就绪 (http://localhost:8000)
