import hashlib

import chromadb


class VectorStore:
    """ChromaDB vector store management for FAQ documents."""

    def __init__(self, persist_dir: str, collection_name: str, embedding_fn):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, documents: list[dict]):
        """Add FAQ documents to the collection.

        Each document dict should have: question, answer, category
        """
        if not documents:
            return

        ids = []
        texts = []
        metadatas = []

        for doc in documents:
            doc_id = hashlib.md5(doc["question"].encode()).hexdigest()
            ids.append(doc_id)
            texts.append(f"问题：{doc['question']}\n回答：{doc['answer']}")
            metadatas.append(
                {
                    "question": doc["question"],
                    "answer": doc["answer"],
                    "category": doc.get("category", "未分类"),
                }
            )

        self.collection.upsert(ids=ids, documents=texts, metadatas=metadatas)

    def query(self, query_text: str, top_k: int = 5) -> list[dict]:
        """Query similar documents. Returns list of results with scores."""
        results = self.collection.query(query_texts=[query_text], n_results=top_k)

        items = []
        if results and results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                distance = results["distances"][0][i] if results["distances"] else 0
                similarity = 1 - distance  # cosine distance to similarity
                items.append(
                    {
                        "id": results["ids"][0][i],
                        "question": results["metadatas"][0][i].get("question", ""),
                        "answer": results["metadatas"][0][i].get("answer", ""),
                        "category": results["metadatas"][0][i].get("category", ""),
                        "score": round(similarity, 4),
                    }
                )
        return items

    def clear(self):
        """Delete and recreate the collection."""
        name = self.collection.name
        ef = self.collection._embedding_function
        metadata = self.collection.metadata
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(
            name=name, embedding_function=ef, metadata=metadata
        )

    def count(self) -> int:
        return self.collection.count()

    def get_stats(self) -> dict:
        """Get collection statistics including category breakdown."""
        total = self.collection.count()
        stats = {"total_documents": total, "collection_name": self.collection.name}

        if total > 0:
            all_docs = self.collection.get(include=["metadatas"])
            categories = {}
            for meta in all_docs["metadatas"]:
                cat = meta.get("category", "未分类")
                categories[cat] = categories.get(cat, 0) + 1
            stats["categories"] = categories

        return stats
