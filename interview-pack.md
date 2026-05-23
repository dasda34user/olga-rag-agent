# 面试材料包 — OLGA 三路路由 RAG Agent 项目

## Profile

- 目标岗位：AI 智能体开发实习生（AI Agent Development Intern）
- 当前水平：学过 LangChain 课程，独立完成过一个双工具 ReAct Agent 项目，本项目为进阶
- 技术栈：Python + LangChain 1.x / LangGraph / FAISS / DeepSeek API
- 时间预算：已投入 1 天
- 资源：Windows 11，无 GPU/Docker，DeepSeek API + HuggingFace CPU 嵌入
- 运行深度：smoke-test + 适配改造（Ollama → DeepSeek/HuggingFace）
- 项目来源：[turnerdan/olga](https://github.com/turnerdan/olga) — Ontology-Linked Generalized Assistant

---

## STAR 简历项目（4-5 行）

**OLGA — 基于 LangGraph 的三路路由 RAG 智能体** — 个人项目

- 针对 AI Agent 岗位对智能体设计与 RAG 技术的要求，选择开源项目 OLGA 作为基线，完整分析其 LangGraph StateGraph 架构：路由分类 → chat/RAG/web 三路分发的智能体编排机制
- 将项目从 Ollama 本地模型依赖迁移为云端 API 架构：LLM 层接入 DeepSeek API（ChatOpenAI 协议）、嵌入层替换为 HuggingFace sentence-transformers（all-MiniLM-L6-v2）、FAISS 索引重建，实现模型无关可切换
- 深入理解 RAG 链路：Persona Markdown → TextLoader 分块 → HuggingFace 嵌入向量化 → FAISS 语义检索 → LLM 融合生成，并适配国内网络环境（hf-mirror 镜像、ddgs 搜索替换 DuckDuckGo HTML）
- 使用 FastAPI + Pydantic 将 Agent 封装为 RESTful 服务（路由决策 + 人格模式 + 回复结构化返回），通过 `.env` 配置实现模型供应商一行切换，无需改代码；项目可通过 `uv run python api.py` 启动 HTTP 服务或 `uv run python app.py` 启动交互式 CLI

---

## 面试官拷问 Q&A

### Q1: 这个 OLGA 项目的架构是怎样的？和普通的 ChatBot 有什么本质区别？

OLGA 是一个**路由式智能体**，不是简单的 "接收消息 → 调 LLM → 返回"：

```
用户输入
  │
  ▼
路由分类器 (classifier LLM)
  │ 判断走 chat / rag / web
  ├── chat: 人格化对话 + FAISS 记忆召回
  ├── rag:  FAISS 文档检索增强生成
  └── web:  ddgs 实时网页搜索
```

**和普通 ChatBot 的三个本质区别**：
1. **不是每条消息都调同一个 LLM**——路由分类器先用轻量推理决定"走哪条路"
2. **有外部知识注入**——RAG 从 FAISS 向量库检索相关记忆片段，拼到 Prompt 里再给 LLM
3. **有状态记忆**——RollingMemory 保存 99 轮对话历史，不是纯无状态

### Q2: RAG 的完整链路是怎样的？以 "我的工作人格是什么" 为例。

1. **离线阶段（索引构建）**：
   - `personalities/work.md` → `TextLoader` 读取 → `RecursiveCharacterTextSplitter` 500 字分块 → `HuggingFaceEmbeddings` 嵌入（384 维向量）→ 存入 `faiss_indexes/work/`

2. **在线阶段（检索增强）**：
   - 用户问 "我的工作人格是什么" → `query_persona_store()` 调用 `FAISS.similarity_search(query, k=4)` → 返回最相关的 4 个文本片段
   - 这 4 个片段 + 对话记忆片段 + 用户原始问题 → 拼接成 QA Prompt → 送给 DeepSeek LLM → 生成最终回答

3. **为什么用 FAISS 而不是直接全文搜索？**
   - 全文搜索只能匹配关键词，问 "你有什么能力" 和 markdown 里的 "capabilities" 字面不匹配但语义相关
   - 嵌入向量用余弦相似度衡量语义距离，能召回同义表达

### Q3: 你做了什么改造？为什么这样做？

| 改造项 | 原实现 | 改为 | 原因 |
|--------|--------|------|------|
| LLM 层 | `ChatOllama(model="granite3.3:8b")` 本地模型 | `ChatOpenAI` → DeepSeek API | 本地无 GPU 跑不动 8B 模型；DeepSeek API 更稳定 |
| 嵌入层 | `OllamaEmbeddings(model="nomic-embed-text")` | `HuggingFaceEmbeddings("all-MiniLM-L6-v2")` | 消除 Ollama 依赖，纯 Python + CPU 可跑 |
| FAISS 索引 | 基于 nomic-embed-text 768 维 | 重建为 384 维（all-MiniLM-L6-v2） | 嵌入模型变了，向量维度不兼容，必须重建 |
| 网络适配 | DuckDuckGo HTML 爬取 | `ddgs` 库（Python API） | `html.duckduckgo.com` 在国内网络不可达 |
| 模型下载 | HuggingFace 直连 | `HF_ENDPOINT=https://hf-mirror.com` | 国内镜像加速 |

**关键点**：所有这些配置都在 `.env` 文件中，换模型供应商不需要改一行代码。

### Q4: 路由分类器是怎么工作的？为什么要单独用一个 LLM 做分类？

```python
def classify_mode_and_tool(prompt: str) -> dict:
    classifier = get_classifier_model()  # DeepSeek ChatOpenAI
    system_prompt = """Route to mode + tool. Respond ONLY with JSON5."""
    result = classifier.invoke(system_prompt + prompt)
    return json5.loads(result.content)
    # → {"mode": "work", "tool": "rag"}
```

**为什么单独分类而不让 Agent 自己判断？**
- **可控性**：分类结果是确定性的 JSON，不会出现 Agent 自由发挥选错工具
- **成本**：分类只需要一次轻量推理（几个 token），而 Agent 的 ReAct 循环可能反复调用 LLM
- **可观测**：每次路由决策都有明确日志，方便调试和监控

**兜底机制**：如果分类器返回的不是合法 JSON5 → 默认为 `{"mode": "work", "tool": "chat"}`，保证系统不会崩溃。

### Q5: LangGraph StateGraph 和旧版 LangChain Chain 有什么不同？

OLGA 用了 LangGraph 的 `StateGraph`：

```python
class OlgaState(TypedDict):
    prompt: str
    mode: str
    result: str

graph = StateGraph(OlgaState)
graph.add_node("respond", search_or_respond_lambda)
graph.set_entry_point("respond")
```

**核心差异**：

| | Chain（旧） | StateGraph（新） |
|---|---|---|
| 抽象模型 | 线性管道 A→B→C | 有向图，支持循环和条件分支 |
| 状态管理 | 无显式状态 | TypedDict 强类型状态，节点读写同一个 state |
| 扩展性 | 加一步要改整条链 | 加一个 node + edge 即可 |
| 调试 | 黑盒 | 每个 node 输入输出可见，支持 LangSmith 追踪 |

虽然 OLGA 当前图只有 1 个节点（因为路由在节点内部），但这个架构天然支持扩展到多节点协作。

### Q6: FAISS 向量检索的原理是什么？为什么向量维度从 768 变成 384？

1. **嵌入（Embedding）**：用 all-MiniLM-L6-v2 模型把文本映射为 384 维浮点数向量。语义相近的文本，向量在空间中距离也近。

2. **索引（Indexing）**：FAISS 用 IVF（Inverted File）或 Flat 索引组织这些向量，支持快速近似最近邻搜索。

3. **检索（Retrieval）**：用户 query → 嵌入为向量 → 在 FAISS 中找 top-k 余弦相似度的文档。

**维度变化**：原来的 nomic-embed-text（Ollama）输出 768 维，all-MiniLM-L6-v2（HuggingFace）输出 384 维。维度不兼容意味着新旧向量无法在同一空间做相似度计算，所以必须重建索引。384 维对于 persona 级别的短文本已经足够，且推理更快。

### Q7: 如果要把 OLGA 部署到线上，你会怎么改？

1. **交互层**：当前是 CLI 交互循环，应该像 agents 项目一样用 FastAPI 封装成 RESTful 服务
2. **嵌入缓存**：每次加载 HuggingFaceEmbeddings 都要初始化模型（~80MB），应该用单例模式或模块级全局变量
3. **并发**：FAISS 的 `similarity_search` 是线程安全的，但 `load_local` 不是，需要加锁
4. **Persona 热更新**：当前 persona 在启动时加载，线上应该支持不重启更新 FAISS 索引
5. **监控**：记录每次路由决策的 distribution（chat/rag/web 各占多少比例）、检索延迟、LLM token 消耗

### Q8: 这个项目的最大限制是什么？

1. **FAISS 索引是静态的**：persona 内容改了需要手动重建索引，没有自动同步机制
2. **嵌入模型是英文优化的**：all-MiniLM-L6-v2 主要面向英文，中文语义检索精度会下降。如果做中文场景应该换 `BAAI/bge-large-zh-v1.5`
3. **路由分类器只有一个 LLM**：分类和生成用同一个 DeepSeek 模型，可以优化为更轻量的分类模型降低成本
4. **无多轮工具协作**：和 agents 项目的 ReAct Agent 不同，OLGA 每条消息只走一条路由，不能 "先搜索再 RAG 再总结"

**下一步**：把两个项目的优势合并——用 OLGA 的 RAG + Persona + Memory 架构，加上 agents 项目的多 Tool ReAct 循环。

---

## 核心代码讲解稿（面试现场 5 分钟）

### 启动命令

```bash
cd D:\FILE\CODE\py\olga
uv run python app.py --debug
# 或直接测核心模块
uv run python -c "from langgraph_router import run_graph; ..."
```

### 配置文件 (.env)

```env
OPENAI_API_KEY=sk-xxx              # DeepSeek API Key
OPENAI_BASE_URL=https://api.deepseek.com
MODEL_NAME=deepseek-chat
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
HF_ENDPOINT=https://hf-mirror.com  # 国内镜像
```

### 架构图（从外到内）

```
app.py (CLI 循环)
  │ state = {"prompt": user_input, "mode": "work"}
  ▼
langgraph_router.py: StateGraph(OlgaState)
  │ 单节点 "respond"
  ▼
tools/responding.py: search_or_respond_tool
  │
  ├─ classify_mode_and_tool(prompt) → {"tool": "chat"/"rag"/"web"}
  │
  ├─ [chat] → chat_response_tool → respond_with_chat_memory
  │              └─ query_persona_store → FAISS.search → LLM QA
  │
  ├─ [rag]  → rag_query_tool → query_persona_store → FAISS + LLM
  │
  └─ [web]  → web_search_tool → ddgs.text(query) → 返回搜索结果
```

### 关键文件职责

| 文件 | 职责 |
|------|------|
| `app.py` | CLI 入口，参数解析（--debug, --bench） |
| `langgraph_router.py` | StateGraph 定义 + 编译 |
| `routing_classifier.py` | LLM 分类器，判断走 chat/rag/web |
| `tools/responding.py` | 三个 Tool 的 LangChain @tool 定义 |
| `rag.py` | FAISS 加载 + 检索 + LLM QA 链 |
| `chat.py` | 对话模式：记忆召回 + Persona + 历史拼接 |
| `tools/web.py` | ddgs 实时搜索 |
| `memory.py` | RollingMemory（deque, max 99 条） |
| `utils/model_router.py` | LLM + Embedding 模型工厂 |
| `persona.py` | Persona 系统提示词 |
| `personalities/*.md` | 各模式 Persona 定义（work/play） |

### 我的改动清单

| 文件 | 改了什么 |
|------|---------|
| `utils/model_router.py` | `ChatOllama` → `ChatOpenAI`(DeepSeek)；`OllamaEmbeddings` → `HuggingFaceEmbeddings`；新增 `HF_ENDPOINT` 支持 |
| `chat.py` | `ChatOllama` → `get_model("chat")` |
| `tools/web.py` | DuckDuckGo HTML 爬取 → `ddgs` Python 库 |
| `.env` | 新增完整的 API/模型/镜像配置 |
| `faiss_indexes/work/` | 重建（nomic-embed-text 768d → all-MiniLM-L6-v2 384d） |

### 一个值得一提的坑

**问题**：FAISS 索引加载时报 pickle 反序列化安全警告。
**原因**：FAISS 的 `load_local` 默认阻止 `allow_dangerous_deserialization`（防止恶意 pickle 注入）。
**解决**：`FAISS.load_local(..., allow_dangerous_deserialization=True)`。面试时提这个可以引出 Python pickle 安全话题——生产环境应该只加载自己构建的可信索引。

---

## PPT 提示词

> 帮我做一个技术面试用的项目展示 PPT，主题是 "OLGA — 基于 LangGraph 的三路路由 RAG 智能体"。包含：
>
> 1. **封面**：项目名 OLGA (Ontology-Linked Generalized Assistant) + 岗位 "AI Agent 开发实习生" + 技术栈标签 (LangGraph / FAISS / RAG / DeepSeek)
> 2. **问题背景**：普通 ChatBot 的局限——无记忆、无外部知识、无路由。OLGA 解决什么问题？
> 3. **架构图（重点页）**：用户输入 → 路由分类器 → chat/RAG/web 三路分发，每路标注技术实现
> 4. **RAG 链路详解**：Markdown → TextLoader → 分块 → HuggingFace 嵌入 → FAISS 索引 ← 用户 query → 检索 → LLM 融合。用左右对照：离线索引构建 | 在线检索增强
> 5. **改造工作**：Ollama → DeepSeek + HuggingFace CPU + FAISS 重建 + 网络适配。一张表列出 5 项改造
> 6. **验证结果**：三路路由实测截图（Persona 记忆 / 情感对话 / Web 搜索），每个一句话
> 7. **技术深挖**：StateGraph vs Chain、为什么单独用分类器、FAISS 原理一句话
> 8. **限制与规划**：FAISS 静态索引、中文嵌入优化、合并 Agent 多工具循环
>
> 风格：深色背景，蓝绿渐变，每页 3-5 个要点，代码块用等宽字体高亮，中英技术术语混用。

---

## 投递检查表

- [ ] 简历中 OLGA 项目是否覆盖了 JD 关键词：LangChain、RAG、智能体设计、Python、API 集成？
- [ ] 是否能用口语讲清 "路由分类 → 三路分发 → RAG 检索 → LLM 生成" 全链路？
- [ ] 是否准备好被追问 FAISS 原理（向量相似度、IndexFlatIP vs IndexIVF、维度含义）？
- [ ] 是否准备好回答 "你做了什么改造、为什么"（Ollama→DeepSeek、FAISS 重建、网络适配）？
- [ ] 是否准备好回答 "最大限制 + 下一步"？
- [ ] 是否准备好比较 agents 项目和 OLGA 项目，说清各自的适用场景？
- [ ] 项目是否可以随时 `uv run python app.py --debug` 演示？
- [ ] `.env` 是否在 `.gitignore` 中？
- [ ] 如果问你 "RAG 和普通搜索的区别"，能否用 FAISS 的语义匹配解释？

---

## 两个项目的面试策略

| | agents (双工具 ReAct) | OLGA (三路路由 RAG) |
|---|---|---|
| **一句话定位** | Tool-using 智能体，自动选择工具完成计算/搜索任务 | RAG 增强智能体，有记忆、有人格、有知识库 |
| **主打概念** | ReAct 循环、Tool 注册、@tool 装饰器 | RAG 链路、FAISS 向量检索、路由分类 |
| **JD 命中区** | 智能体开发平台、Tool 调用、Prompt Engineering | RAG、语义检索、系统设计、API 集成 |
| **哪个先讲** | 简历上放 OLGA（复杂度更高），面试时提 agents 作为"我还做了一个更聚焦 Tool-using 的项目" | |

**面试套路**：主项目讲 OLGA（展示深度），被问 "还做过什么" 时自然引出 agents 项目（展示广度），最后说"下一步想把两个项目合并，做出既有 RAG 知识库又有 Tool 调用能力的 Agent"——这叫项目规划能力。
