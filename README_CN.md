# OLGA RAG Agent — 学习指南

## 项目概述

三路路由 RAG 智能体。LangGraph StateGraph + FAISS/Milvus 向量检索 + Persona 记忆。

## 核心概念

### 1. 三路路由

```
用户输入 → LLM 分类器 → chat / RAG / web 三选一
                         │      │      │
                    人格对话  文档检索  实时搜索
```

不是 Agent 自己选 Tool，而是独立的分类器先判断"该走哪条路"。

### 2. RAG 链路

```
离线: Persona Markdown → TextLoader → 分块 → HuggingFace 嵌入 → FAISS/Milvus 索引
在线: 用户问题 → 向量化 → 索引检索 (k=4) → LLM 融合 → 回答
```

### 3. FAISS vs Milvus

```
FAISS: 本地向量检索库, save_local() 手动持久化
Milvus: 向量数据库, 自动持久化 + 元数据过滤 (mode=work)
```

项目中 `milvus_store.py` 实现了完整迁移。

### 4. Persona 记忆

```
personalities/work.md → FAISS/Milvus 索引 → 用户问 "work personality" → 语义召回最相关的人格片段
```

不是硬编码 System Prompt，而是从向量库中动态召回。

## 文件结构

| 文件 | 作用 |
|------|------|
| `langgraph_router.py` | StateGraph 定义 |
| `routing_classifier.py` | LLM 分类器 (chat/rag/web) |
| `rag.py` | RAG 检索 + LLM QA 链 |
| `chat.py` | 人格对话 (内部也走 RAG) |
| `tools/responding.py` | 3 个 Tool 定义 |
| `milvus_store.py` | Milvus 向量存储 (新增) |
| `api.py` | FastAPI 接口 |

## 启动

```bash
uv run python app.py --debug        # CLI
uv run python api.py                # FastAPI (http://localhost:8002/docs)
```
