from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    LLM_API_KEY: str = ""
    LLM_API_BASE: str = "https://api.minimaxi.com/anthropic"
    LLM_MODEL: str = "MiniMax-M2.7"
    LLM_MODEL_PRIMARY: str = "MiniMax-M2.7"  # 主力模型（复杂问题）
    LLM_MODEL_LIGHT: str = "MiniMax-M2.7"    # 轻量模型（简单问题）
    LLM_USE_LIGHT_FOR_SIMPLE: bool = True     # 是否对简单问题使用轻量模型
    EMBEDDING_MODEL_NAME: str = "shibing624/text2vec-base-chinese"
    CHROMA_PERSIST_DIR: str = "./chroma_data"
    CHROMA_COLLECTION_NAME: str = "steel_faq"
    TOP_K: int = 5
    SIMILARITY_THRESHOLD: float = 0.3
    MAX_CONTEXT_LENGTH: int = 4000
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    ENABLE_SENSITIVE_FILTER: bool = True  # 是否启用敏感信息过滤
    ENABLE_RERANK: bool = False           # 是否启用重排序
    RERANK_TOP_K: int = 20                # 重排序前的召回数量
    RERANK_MODEL: str = "BAAI/bge-reranker-base"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
