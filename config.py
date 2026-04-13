from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    LLM_API_KEY: str = ""
    LLM_API_BASE: str = "https://api.tu-zi.com/v1"
    LLM_MODEL: str = "claude-sonnet-4-5-20250929"
    EMBEDDING_MODEL_NAME: str = "shibing624/text2vec-base-chinese"
    CHROMA_PERSIST_DIR: str = "./chroma_data"
    CHROMA_COLLECTION_NAME: str = "steel_faq"
    TOP_K: int = 5
    SIMILARITY_THRESHOLD: float = 0.3
    MAX_CONTEXT_LENGTH: int = 4000
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
