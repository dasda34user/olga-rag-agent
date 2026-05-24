"""
Milvus Vector Store — OLGA 向量存储升级 (FAISS → Milvus Lite)

Milvus vs FAISS:
  FAISS: 本地向量检索库, 无持久化, 无元数据过滤, 单机
  Milvus: 分布式向量数据库, Collection 管理, 标量过滤, 持久化

用法:
  from milvus_store import MilvusPersonaStore
  store = MilvusPersonaStore()
  store.create_from_markdown("personalities/")
  results = store.search("work personality", top_k=4)
"""

import os, sys
from pathlib import Path
from typing import List, Dict
from dotenv import load_dotenv
load_dotenv()

from pymilvus import (
    MilvusClient, DataType,
    FieldSchema, CollectionSchema,
)
from langchain_huggingface import HuggingFaceEmbeddings


class MilvusPersonaStore:
    """基于 Milvus Lite 的 Persona 向量存储"""

    def __init__(self, db_path: str = "milvus_olga.db", collection_name: str = "persona_memory"):
        self.db_path = db_path
        self.collection_name = collection_name
        self.client = MilvusClient(str(db_path))
        self.embeddings = HuggingFaceEmbeddings(
            model_name=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        )
        self.dim = 384  # all-MiniLM-L6-v2

    def create_collection(self):
        """创建 Milvus Collection (Schema 定义)"""
        if self.client.has_collection(self.collection_name):
            self.client.drop_collection(self.collection_name)

        # Milvus Schema: 向量 + 标量元数据
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=100),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.dim),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=2000),
            FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="mode", dtype=DataType.VARCHAR, max_length=20),
        ]
        schema = CollectionSchema(fields, description="OLGA Persona Memory")
        self.client.create_collection(self.collection_name, schema=schema)

        # Milvus Lite 自动创建索引, 无需手动指定

    def ingest_markdown(self, persona_dir: str = "personalities"):
        """从 Markdown 文件导入 Persona 到 Milvus"""
        persona_path = Path(persona_dir)
        docs = []
        for md_file in persona_path.glob("*.md"):
            text = md_file.read_text(encoding="utf-8")
            # 按段落分块
            chunks = [c.strip() for c in text.split("\n\n") if c.strip() and not c.startswith("#")]
            for i, chunk in enumerate(chunks):
                docs.append({
                    "text": chunk,
                    "source": md_file.name,
                    "mode": md_file.stem,  # work / play
                })

        # 批量向量化 + 插入
        vectors = self.embeddings.embed_documents([d["text"] for d in docs])
        entities = [
            {
                "id": f"{d['source']}_{i}",
                "vector": vectors[i],
                "text": d["text"],
                "source": d["source"],
                "mode": d["mode"],
            }
            for i, d in enumerate(docs)
        ]
        self.client.insert(self.collection_name, entities)
        self.client.flush(self.collection_name)
        print(f"Milvus: ingested {len(entities)} chunks from {len(docs)} documents", file=sys.stderr)

    def search(self, query: str, mode: str = None, top_k: int = 4) -> List[Dict]:
        """语义搜索 + 元数据过滤"""
        query_vec = self.embeddings.embed_query(query)

        # 元数据过滤 (按 mode 筛选)
        expr = f'mode == "{mode}"' if mode else None

        results = self.client.search(
            collection_name=self.collection_name,
            data=[query_vec],
            limit=top_k,
            filter=expr,
            output_fields=["text", "source", "mode"],
        )
        return [
            {"text": r["entity"]["text"], "source": r["entity"]["source"],
             "mode": r["entity"]["mode"], "score": r["distance"]}
            for r in results[0]
        ]

    def get_stats(self) -> Dict:
        """获取 Collection 统计"""
        stats = self.client.get_collection_stats(self.collection_name)
        return {"row_count": stats["row_count"], "collection": self.collection_name}

    # FAISS 兼容接口 (让 OLGA 的 rag.py 可以平滑切换)
    def similarity_search(self, query: str, k: int = 4) -> List:
        """兼容 FAISS 的 similarity_search 接口"""
        results = self.search(query, top_k=k)
        # 包装为类似 LangChain Document 的对象
        class FakeDoc:
            def __init__(self, content):
                self.page_content = content
        return [FakeDoc(r["text"]) for r in results]


# ═══════════════════════════════════════════════════════════
# FAISS vs Milvus — 面试必问对比
# ═══════════════════════════════════════════════════════════
#
# | 维度         | FAISS              | Milvus                    |
# |-------------|--------------------|---------------------------|
# | 本质         | 向量检索库          | 向量数据库                  |
# | 持久化       | save_local() 手动   | 自动持久化                  |
# | 元数据过滤   | 不支持              | SQL-like 标量过滤           |
# | 分布式       | 不支持              | 支持 (主从/分片)             |
# | 索引类型     | Flat/IVF/HNSW      | 11+ 种索引                 |
# | 一致性       | 无                  | 支持多一致性级别              |
# | 适用场景     | 原型/单机/嵌入式      | 生产/多服务/海量数据           |
# | 安装         | pip install faiss   | pip install pymilvus (Lite) |
#
# Milvus Lite: 嵌入式版本, 无需 Docker, 单文件 SQLite 存储,
# 兼容完整 Milvus API。适合开发和小规模部署。
#
# 升级后的价值:
#   1. 持久化: 重启不丢数据 (FAISS 需要手动 save/load)
#   2. 过滤: "只搜 work mode 的记忆" → filter='mode=="work"'
#   3. Schema: 向量 + 标量字段, 结构化程度更高
#   4. 面试: FAISS→Milvus 的迁移经验是向量数据库的核心面试题
