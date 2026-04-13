# LangChain & LangGraph 技术指南

> 面向未接触过这些框架的技术人员，从「为什么需要」到「怎么工作」，逐层讲透。

---

## 目录

1. [先讲背景：直接调 API 有什么问题？](#1-先讲背景直接调-api-有什么问题)
2. [LangChain 是什么](#2-langchain-是什么)
3. [LangGraph 是什么](#3-langgraph-是什么)
4. [三者关系一张图](#4-三者关系一张图)
5. [核心概念速查表](#5-核心概念速查表)
6. [实际场景对照](#6-实际场景对照)
7. [什么时候不需要它们](#7-什么时候不需要它们)
8. [快速上手路径](#8-快速上手路径)

---

## 1. 先讲背景：直接调 API 有什么问题？

假设你要做一个「智能客服」，最朴素的方式是：

```python
import openai

response = openai.chat.completions.create(
    model="gpt-4",
    messages=[{"role": "user", "content": "退款政策是什么？"}]
)
print(response.choices[0].message.content)
```

看起来很简单，但真实业务会迅速暴露一系列问题：

| 问题 | 具体表现 |
|------|---------|
| **模型不知道你的业务数据** | 它不知道你公司的退款政策、产品信息、订单数据 |
| **单次对话没有记忆** | 用户说了 10 句话，模型每次都只看到最后一句 |
| **模型不会主动执行操作** | 它不会帮用户查数据库、调接口、发邮件 |
| **流程无法编排** | 先查知识库 → 判断意图 → 查订单 → 生成回复，这种多步流程写起来全是 if-else |
| **换模型要改一堆代码** | 今天用 OpenAI，明天想换 Claude，代码要大面积重写 |
| **输出格式不可控** | 你要 JSON，它给你一段散文 |

**LangChain 和 LangGraph 就是来解决这些问题的。**

---

## 2. LangChain 是什么

### 一句话定义

> LangChain 是一个 **LLM 应用开发框架**，提供了一套标准化的组件和组合方式，让你像搭积木一样构建 AI 应用。

### 它解决什么问题

把上面的问题逐个对应：

```
模型不知道业务数据  →  LangChain 提供 RAG（检索增强生成）组件
没有记忆           →  LangChain 提供 Memory（对话记忆）组件
不会执行操作       →  LangChain 提供 Tools（工具调用）组件
换模型要改代码     →  LangChain 提供统一的模型接口抽象层
输出不可控         →  LangChain 提供 Output Parser（结构化输出）组件
```

### 核心架构

```
┌─────────────────────────────────────────────────────────────┐
│                      你的 AI 应用                            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  │
│   │  Chain    │  │  RAG     │  │  Tools   │  │  Memory  │  │
│   │ (流程编排)│  │(知识检索) │  │(工具调用) │  │(对话记忆) │  │
│   └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘  │
│        │             │             │              │         │
├────────┴─────────────┴─────────────┴──────────────┴─────────┤
│                    LangChain 核心层                          │
│                                                             │
│   ┌──────────────────────────────────────────────────────┐  │
│   │     统一模型接口（Chat Model Interface）               │  │
│   │     OpenAI / Claude / 文心 / 通义 / 本地模型 ...      │  │
│   └──────────────────────────────────────────────────────┘  │
│                                                             │
│   ┌──────────────────────────────────────────────────────┐  │
│   │     向量数据库接口（Vector Store Interface）           │  │
│   │     Pinecone / Chroma / Milvus / FAISS ...           │  │
│   └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### 六大核心模块详解

#### 2.1 Model I/O（模型输入输出）

**解决的问题**：统一不同 LLM 的调用方式，让换模型像换配置一样简单。

```python
# 用 OpenAI
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4")

# 换成 Claude —— 只改这两行，其他代码一行不动
from langchain_anthropic import ChatAnthropic
llm = ChatAnthropic(model="claude-sonnet-4-20250514")

# 调用方式完全一样
response = llm.invoke("你好")
```

这层抽象包含三个子组件：

```
┌─────────────────────────────────────────────┐
│              Model I/O 模块                  │
│                                             │
│  Prompt Template    →  拼装提示词（可复用）   │
│       ↓                                     │
│  Language Model     →  调用 LLM（统一接口）   │
│       ↓                                     │
│  Output Parser      →  解析输出（转结构化）   │
└─────────────────────────────────────────────┘
```

**Prompt Template 示例**：

```python
from langchain_core.prompts import ChatPromptTemplate

# 定义模板，{} 里是变量
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是{company}的客服，用{tone}的语气回答。"),
    ("human", "{question}")
])

# 使用时填入变量
messages = prompt.invoke({
    "company": "某电商",
    "tone": "专业友好",
    "question": "退款要多久？"
})
```

**Output Parser 示例**：

```python
from langchain_core.output_parsers import JsonOutputParser

# 让 LLM 输出的自然语言自动解析为 Python dict
parser = JsonOutputParser()

# 组合：模板 → 模型 → 解析器（这就是一个 Chain）
chain = prompt | llm | parser
result = chain.invoke({"question": "商品信息"})
# result 是一个 dict，不是字符串
```

#### 2.2 Retrieval / RAG（检索增强生成）

**解决的问题**：让模型回答时基于你的私有数据，而不是瞎编。

**RAG 的原理**：

```
用户问题："我们的退款政策是什么？"
       │
       ▼
┌─────────────────────────────────────────────────────┐
│  Step 1: 把问题转成向量（Embedding）                  │
│  "退款政策" → [0.12, -0.34, 0.78, ...]              │
│                                                     │
│  Step 2: 在向量数据库中找最相似的文档片段              │
│  匹配到 → "本公司退款政策：7天无理由退货..."           │
│                                                     │
│  Step 3: 把找到的内容 + 用户问题一起发给 LLM          │
│  "根据以下资料回答用户问题：                          │
│   资料：7天无理由退货...                              │
│   问题：退款政策是什么？"                             │
│                                                     │
│  Step 4: LLM 基于真实资料生成回答（不再是瞎编）        │
└─────────────────────────────────────────────────────┘
```

**为什么不直接把所有文档塞进 Prompt？**

- LLM 的上下文窗口有限（比如 128K token）
- 你的文档可能有几十 MB 甚至几 GB
- 把不相关的内容塞进去反而会干扰模型

**代码示意**：

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# 1. 加载文档
docs = PyPDFLoader("公司手册.pdf").load()

# 2. 切分成小块（因为向量检索是按块匹配的）
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# 3. 转成向量存入向量数据库
vectorstore = Chroma.from_documents(chunks, OpenAIEmbeddings())

# 4. 构建检索器
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})  # 每次取最相关的3段

# 5. 使用时
relevant_docs = retriever.invoke("退款政策")
# 返回最相关的 3 段文档内容
```

#### 2.3 Tools（工具调用）

**解决的问题**：让 LLM 不只是「说」，还能「做」—— 查数据库、调 API、执行计算。

**原理**：

```
用户："帮我查一下订单 ORD-12345 的状态"
       │
       ▼
   LLM 分析意图，决定调用工具
       │
       ▼
   LLM 输出：调用 query_order 工具，参数 order_id="ORD-12345"
       │
       ▼
   LangChain 拦截，执行真正的函数调用
       │
       ▼
   函数返回：{"status": "已发货", "tracking": "SF1234567"}
       │
       ▼
   LLM 拿到结果，生成自然语言回复
       │
       ▼
   "您的订单 ORD-12345 已发货，快递单号 SF1234567。"
```

**代码示意**：

```python
from langchain_core.tools import tool

@tool
def query_order(order_id: str) -> dict:
    """根据订单号查询订单状态"""  # 这段描述会告诉 LLM 这个工具干什么用
    # 实际调用你的数据库/API
    return db.orders.find_one({"id": order_id})

@tool
def send_email(to: str, subject: str, body: str) -> str:
    """发送邮件给指定用户"""
    # 实际发送邮件
    return "邮件发送成功"

# 把工具绑定给 LLM
llm_with_tools = llm.bind_tools([query_order, send_email])
```

> **关键点**：LLM 本身不执行任何代码。它只是「决定」要调用哪个工具、传什么参数。实际执行是 LangChain 框架在做。

#### 2.4 Memory（对话记忆）

**解决的问题**：LLM 天生无状态，每次调用都是全新的。Memory 让多轮对话成为可能。

```
没有 Memory：
  用户：我叫小明          →  LLM：你好小明！
  用户：我刚才说我叫什么？  →  LLM：我不知道你叫什么。❌

有 Memory：
  用户：我叫小明          →  LLM：你好小明！（记录到 Memory）
  用户：我刚才说我叫什么？  →  LLM：你叫小明。✅（从 Memory 读取历史）
```

**原理**：每次调用 LLM 时，把历史对话也一起发过去。

```python
from langchain_core.chat_history import InMemoryChatMessageHistory

store = {}  # session_id → 聊天历史

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# 包装成带记忆的对话
from langchain_core.runnables.history import RunnableWithMessageHistory

chain_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history,
)

# 每次调用时传入 session_id，框架自动管理历史
chain_with_memory.invoke(
    {"question": "我叫小明"},
    config={"configurable": {"session_id": "user-001"}}
)
```

#### 2.5 Chain（链式调用）—— LCEL 表达式

**解决的问题**：把多个组件串成一条流水线，声明式描述数据流向。

LangChain 提供了一种叫 **LCEL（LangChain Expression Language）** 的语法，用 `|` 管道符把组件连起来：

```python
# 一个完整的 RAG Chain
chain = (
    {"context": retriever, "question": RunnablePassthrough()}  # 并行：检索 + 透传问题
    | prompt          # 把检索结果和问题填入模板
    | llm             # 调用 LLM
    | StrOutputParser()  # 提取文本
)

result = chain.invoke("退款政策是什么？")
```

**数据流向**：

```
"退款政策是什么？"
       │
       ├──→ retriever → 检索到 3 段相关文档 ──┐
       │                                      │
       └──→ RunnablePassthrough → 原始问题 ───┤
                                              │
                                              ▼
                                      prompt.invoke({
                                        context: [3段文档],
                                        question: "退款政策是什么？"
                                      })
                                              │
                                              ▼
                                         llm.invoke()
                                              │
                                              ▼
                                     StrOutputParser()
                                              │
                                              ▼
                                     "根据公司政策，..."
```

#### 2.6 Callbacks（回调/可观测性）

**解决的问题**：生产环境需要监控 LLM 调用耗时、Token 消耗、中间结果。

```python
# 例：接入 LangSmith 做全链路追踪
# 只需设置环境变量，零代码侵入
# LANGCHAIN_TRACING_V2=true
# LANGCHAIN_API_KEY=xxx

# 每次 chain.invoke() 的每个步骤都会被记录：
#   - 输入输出
#   - 耗时
#   - Token 用量
#   - 错误信息
```

### LangChain 的局限

上面这些能力覆盖了 **线性流程**（A → B → C），但现实中的 AI 应用往往需要：

- **条件分支**：根据用户意图走不同路径
- **循环**：工具调用失败了要重试，模型输出不合格要重新生成
- **人工介入**：某些步骤需要人类审批
- **并行执行**：同时查多个数据源
- **状态管理**：复杂的多步骤流程需要维护全局状态

这就是 LangGraph 登场的原因。

---

## 3. LangGraph 是什么

### 一句话定义

> LangGraph 是一个 **基于图（Graph）的 AI Agent 编排框架**，让你用「节点 + 边」来定义复杂的、有状态的、支持循环和分支的 AI 工作流。

### LangChain vs LangGraph 的关系

```
LangChain  =  乐高积木块（组件库）
LangGraph  =  乐高说明书 + 搭建平台（编排引擎）

LangChain 提供：模型调用、RAG、工具、记忆等基础能力
LangGraph 提供：把这些能力编排成复杂工作流的方法
```

**类比**：

| | LangChain (Chain) | LangGraph (Graph) |
|---|---|---|
| 流程模型 | 流水线（A → B → C） | 流程图（有分支、循环、并行） |
| 适合场景 | 简单直通流程 | 复杂 Agent、多步推理 |
| 状态管理 | 简单 | 内置全局状态（State） |
| 人工介入 | 不支持 | 原生支持（Human-in-the-loop） |
| 错误恢复 | 需自己写 | 内置 checkpoint、可从断点恢复 |

### 核心概念

LangGraph 只有三个核心概念：

```
┌──────────────────────────────────────────────┐
│                                              │
│   State（状态）                               │
│   ─────────────                              │
│   一个字典/对象，贯穿整个流程                   │
│   所有节点共享读写                             │
│   类似 React 的全局状态                        │
│                                              │
│   Node（节点）                                │
│   ─────────────                              │
│   一个 Python 函数                            │
│   接收 State → 做些事情 → 返回 State 更新      │
│   类似流程图里的一个方框                        │
│                                              │
│   Edge（边）                                  │
│   ─────────────                              │
│   节点之间的连线                               │
│   可以是固定的（A 永远到 B）                    │
│   也可以是条件的（if X then B else C）          │
│                                              │
└──────────────────────────────────────────────┘
```

### 一个完整例子：智能客服 Agent

**需求**：用户提问 → 判断意图 → 查知识库 or 查订单 or 转人工 → 生成回复

**用 if-else 硬写**（不用框架）：

```python
# 没有框架时的混乱代码
def handle_message(user_input):
    intent = call_llm_for_intent(user_input)

    if intent == "查知识库":
        docs = search_knowledge_base(user_input)
        response = call_llm_with_context(user_input, docs)
        if quality_check(response) == "不合格":
            docs = search_again_with_different_query(user_input)
            response = call_llm_with_context(user_input, docs)
            if quality_check(response) == "不合格":
                return transfer_to_human()
        return response

    elif intent == "查订单":
        order_id = extract_order_id(user_input)
        if not order_id:
            return "请提供订单号"
        order = query_order_api(order_id)
        if not order:
            return "未找到订单"
        response = call_llm_to_summarize(order)
        return response

    elif intent == "转人工":
        return transfer_to_human()

    else:
        # ... 更多分支
        pass
```

问题：嵌套深、难维护、加新流程要改一堆、没有重试和状态恢复。

**用 LangGraph 写**：

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal

# ========== 第一步：定义状态 ==========
class State(TypedDict):
    user_input: str          # 用户输入
    intent: str              # 识别的意图
    context: list[str]       # 检索到的文档
    order_info: dict         # 订单信息
    response: str            # 最终回复
    retry_count: int         # 重试次数

# ========== 第二步：定义节点（每个都是普通函数） ==========

def classify_intent(state: State) -> dict:
    """节点1：意图分类"""
    intent = llm.invoke(f"判断以下问题的意图：{state['user_input']}")
    return {"intent": intent}

def search_knowledge(state: State) -> dict:
    """节点2：知识库检索"""
    docs = retriever.invoke(state["user_input"])
    return {"context": docs}

def query_order(state: State) -> dict:
    """节点3：查询订单"""
    order = order_api.query(state["user_input"])
    return {"order_info": order}

def generate_response(state: State) -> dict:
    """节点4：生成回复"""
    response = llm.invoke(
        f"根据以下信息回答：\n{state.get('context', '')}\n{state.get('order_info', '')}"
    )
    return {"response": response}

def quality_check(state: State) -> dict:
    """节点5：质量检查"""
    score = llm.invoke(f"评估回复质量（1-10）：{state['response']}")
    return {"quality_score": int(score)}

# ========== 第三步：定义路由（条件边） ==========

def route_by_intent(state: State) -> Literal["search_knowledge", "query_order", "transfer_human"]:
    """根据意图决定下一步"""
    if state["intent"] == "知识查询":
        return "search_knowledge"
    elif state["intent"] == "订单查询":
        return "query_order"
    else:
        return "transfer_human"

def route_by_quality(state: State) -> Literal["generate_response", "__end__"]:
    """质量不合格则重新生成"""
    if state["quality_score"] < 7 and state.get("retry_count", 0) < 3:
        return "generate_response"  # 循环回去重新生成
    return "__end__"

# ========== 第四步：组装成图 ==========

graph = StateGraph(State)

# 添加节点
graph.add_node("classify_intent", classify_intent)
graph.add_node("search_knowledge", search_knowledge)
graph.add_node("query_order", query_order)
graph.add_node("generate_response", generate_response)
graph.add_node("quality_check", quality_check)

# 添加边
graph.add_edge(START, "classify_intent")
graph.add_conditional_edges("classify_intent", route_by_intent)
graph.add_edge("search_knowledge", "generate_response")
graph.add_edge("query_order", "generate_response")
graph.add_edge("generate_response", "quality_check")
graph.add_conditional_edges("quality_check", route_by_quality)

# 编译
app = graph.compile()

# 运行
result = app.invoke({"user_input": "我的订单到哪了？", "retry_count": 0})
```

**对应的流程图**：

```
                    ┌───────────────────┐
                    │   classify_intent  │
                    │   （意图分类）      │
                    └─────────┬─────────┘
                              │
              ┌───────────────┼───────────────┐
              │               │               │
              ▼               ▼               ▼
     ┌────────────┐  ┌────────────┐  ┌────────────┐
     │  search_   │  │  query_    │  │  transfer_  │
     │  knowledge │  │  order     │  │  human      │
     │ （查知识库）│  │ （查订单） │  │ （转人工）  │
     └──────┬─────┘  └──────┬─────┘  └────────────┘
            │               │
            └───────┬───────┘
                    ▼
           ┌────────────────┐
           │   generate_    │
           │   response     │
           │  （生成回复）   │
           └───────┬────────┘
                   │
                   ▼
           ┌────────────────┐
           │  quality_check │◄─── 不合格则循环回 generate_response
           │  （质量检查）   │
           └───────┬────────┘
                   │ 合格
                   ▼
                 [END]
```

### LangGraph 的核心能力

#### 3.1 有状态的执行

```python
# State 贯穿所有节点，每个节点只更新自己关心的字段
# 不需要手动在函数之间传参
class State(TypedDict):
    messages: list       # 对话历史
    current_step: str    # 当前步骤
    collected_data: dict # 收集到的数据
    error_count: int     # 错误计数
```

#### 3.2 Checkpoint（断点恢复）

```python
from langgraph.checkpoint.memory import MemorySaver

# 编译时加入 checkpoint
app = graph.compile(checkpointer=MemorySaver())

# 每个节点执行完都会自动保存状态
# 如果中途崩溃，可以从最后一个成功的节点恢复
# 不需要从头跑
```

#### 3.3 Human-in-the-loop（人工介入）

```python
# 在关键节点前暂停，等人类确认
app = graph.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["send_email"]  # 发邮件前暂停
)

# 运行到 send_email 节点会暂停
result = app.invoke({"user_input": "给客户发退款确认邮件"})
# 此时可以检查 state，确认无误后：
app.invoke(None, config)  # 继续执行
```

#### 3.4 Streaming（流式输出）

```python
# 逐步看到每个节点的执行结果
for event in app.stream({"user_input": "你好"}):
    print(event)
    # {"classify_intent": {"intent": "闲聊"}}
    # {"generate_response": {"response": "你好！有什么..."}}
```

#### 3.5 子图（SubGraph）

```python
# 复杂流程可以拆成子图，像函数一样复用
order_subgraph = StateGraph(OrderState)
# ... 定义订单处理子图

main_graph = StateGraph(MainState)
main_graph.add_node("process_order", order_subgraph.compile())
# 主图可以把一个完整的子图当作一个节点
```

---

## 4. 三者关系一张图

```
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│   你的 AI 应用                                                   │
│                                                                 │
│   ┌─────────────────────────────────────────────────────────┐   │
│   │  LangGraph（编排层）                                     │   │
│   │                                                         │   │
│   │  定义工作流：节点 → 条件分支 → 循环 → 并行               │   │
│   │  管理状态、断点恢复、人工介入                             │   │
│   │                                                         │   │
│   │   ┌─────────────────────────────────────────────────┐   │   │
│   │   │  LangChain（组件层）                             │   │   │
│   │   │                                                 │   │   │
│   │   │  每个节点内部使用的积木块：                       │   │   │
│   │   │  • Chat Model（调用 LLM）                       │   │   │
│   │   │  • Retriever（检索知识库）                       │   │   │
│   │   │  • Tools（调用外部工具）                         │   │   │
│   │   │  • Prompt Template（提示词模板）                 │   │   │
│   │   │  • Output Parser（结构化输出）                   │   │   │
│   │   └─────────────────────────────────────────────────┘   │   │
│   └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│   ┌─────────────────────────────────────────────────────────┐   │
│   │  LLM Provider（大模型服务）                              │   │
│   │  OpenAI / Anthropic / 本地模型 / ...                    │   │
│   └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

简单说：

| 层级 | 角色 | 类比 |
|------|------|------|
| LLM Provider | 大脑 | 人脑 |
| LangChain | 技能 | 人会的各项技能（读书、计算、打电话） |
| LangGraph | 工作流 | 工作流程 SOP |

---

## 5. 核心概念速查表

| 概念 | 属于 | 一句话解释 |
|------|------|-----------|
| **Chat Model** | LangChain | 统一的 LLM 调用接口 |
| **Prompt Template** | LangChain | 可复用的提示词模板，支持变量 |
| **Output Parser** | LangChain | 把 LLM 输出转成结构化数据 |
| **Retriever** | LangChain | 从向量数据库检索相关文档 |
| **Tool** | LangChain | 让 LLM 能调用外部函数/API |
| **Chain (LCEL)** | LangChain | 用 `\|` 把组件串成流水线 |
| **Embedding** | LangChain | 把文本转成向量（数字数组） |
| **Vector Store** | LangChain | 存储和检索向量的数据库 |
| **State** | LangGraph | 贯穿工作流的全局状态对象 |
| **Node** | LangGraph | 工作流中的一个步骤（函数） |
| **Edge** | LangGraph | 节点之间的连线（含条件路由） |
| **Checkpoint** | LangGraph | 状态快照，用于断点恢复 |
| **SubGraph** | LangGraph | 可复用的子工作流 |
| **Agent** | 组合概念 | LLM + Tools + 循环推理 = 自主决策的 AI |

---

## 6. 实际场景对照

### 场景 1：简单问答机器人

```
需求：输入问题 → 查知识库 → 回答
复杂度：线性流程，无分支
推荐：LangChain（Chain）就够了，不需要 LangGraph
```

### 场景 2：智能客服系统

```
需求：意图识别 → 多路分发 → 工具调用 → 质量审核 → 转人工
复杂度：有分支、有循环、有人工介入
推荐：LangGraph（编排工作流） + LangChain（底层组件）
```

### 场景 3：自动化数据分析 Agent

```
需求：接收任务 → 自主决定分析步骤 → 写 SQL → 执行 → 画图 → 总结
复杂度：LLM 自主循环决策（ReAct 模式）
推荐：LangGraph 的 ReAct Agent 模板
```

### 场景 4：多 Agent 协作

```
需求：研究员 Agent 收集资料 → 分析师 Agent 写报告 → 审核 Agent 检查
复杂度：多 Agent 协作、串行 + 并行
推荐：LangGraph 多 Agent 架构
```

### 选型决策树

```
你的需求是？
    │
    ├─ 单次 LLM 调用 → 直接用 LLM SDK，不需要框架
    │
    ├─ 线性流程（A→B→C）→ LangChain Chain 就够
    │
    ├─ 有分支/循环/状态 → LangGraph
    │
    ├─ 需要 Agent（LLM 自主决策）→ LangGraph
    │
    └─ 多 Agent 协作 → LangGraph
```

---

## 7. 什么时候不需要它们

框架不是万能的，以下情况可以不用：

| 场景 | 建议 |
|------|------|
| 只是简单调一次 LLM API | 直接用官方 SDK（openai / anthropic） |
| Prompt 固定、流程简单 | 不需要框架，几十行代码搞定 |
| 团队对框架不熟、项目紧急 | 先裸写跑通，后续有需要再引入 |
| 需要极致性能 | 框架有额外开销，高并发场景可能需要自己优化 |

**原则：框架是为了降低复杂度，如果你的场景本身不复杂，引入框架反而增加复杂度。**

---

## 8. 快速上手路径

### 推荐学习顺序

```
第 1 天：理解基本概念
  ├─ 直接调用 LLM API（理解裸调用）
  ├─ 用 LangChain 做同样的事（理解抽象层的价值）
  └─ 写一个简单的 RAG（理解检索增强）

第 2 天：掌握 LangChain 核心
  ├─ Prompt Template + Output Parser
  ├─ LCEL Chain 语法
  └─ Tool 定义和使用

第 3 天：进入 LangGraph
  ├─ State + Node + Edge 概念
  ├─ 写一个有条件分支的工作流
  └─ 写一个带循环的 ReAct Agent

第 4 天：实战
  ├─ 结合项目需求搭建真实应用
  ├─ 加入 Checkpoint 和 Streaming
  └─ 部署和监控
```

### 安装

```bash
# 核心包
pip install langchain langchain-core langgraph

# 根据使用的模型安装对应包
pip install langchain-openai      # OpenAI
pip install langchain-anthropic   # Claude
pip install langchain-community   # 社区集成（向量数据库等）

# 向量数据库（选一个）
pip install chromadb              # 本地轻量级
pip install pinecone-client       # 云端托管
```

### 官方资源

| 资源 | 地址 |
|------|------|
| LangChain 文档 | https://python.langchain.com/docs/ |
| LangGraph 文档 | https://langchain-ai.github.io/langgraph/ |
| LangSmith（监控） | https://smith.langchain.com/ |
| 官方教程 | https://python.langchain.com/docs/tutorials/ |

---

## 附录：常见疑问

### Q: LangChain 和 LangGraph 必须一起用吗？

**不必须。** LangGraph 可以独立使用，节点里的函数可以是任意 Python 代码，不一定要用 LangChain 的组件。但两者配合使用效率最高——LangChain 提供现成的 LLM 调用、RAG、Tool 等组件，LangGraph 负责编排。

### Q: 我已经用了 LangChain 的 Chain，还需要迁移到 LangGraph 吗？

**看复杂度。** 如果你的 Chain 足够简单（线性流程），没必要迁移。当你发现自己在 Chain 里写大量 if-else、需要循环重试、需要人工审批时，就是该用 LangGraph 的信号。

### Q: Agent 和 Chain 有什么区别？

```
Chain：你预先定义好了每一步做什么（确定性流程）
Agent：LLM 自己决定下一步做什么（自主决策，不确定性流程）

Chain  = 流水线工人，按 SOP 做
Agent  = 知识工作者，自己判断下一步
```

### Q: 学习成本高吗？

**LangChain 核心概念 1-2 天可以上手，LangGraph 再加 1-2 天。** 最大的坑不在框架本身，而在于 Prompt 工程和 RAG 调优——这些跟框架无关，是 LLM 应用的通用挑战。

### Q: 生产环境能用吗？

**可以。** LangChain 和 LangGraph 已被大量企业用于生产环境。但要注意：
- 框架更新频率高，锁定版本号
- 复杂流程做好错误处理和降级
- 用 LangSmith 或自建监控追踪每次调用
