import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
dotenv_path = ROOT_DIR / ".env"
if dotenv_path.exists():
    load_dotenv(dotenv_path)

class Settings:
    # Project paths
    PROJECT_ROOT: Path = ROOT_DIR
    RAW_DATA_DIR: str = os.getenv("RAW_DATA_DIR", str(ROOT_DIR / "ValidPatients"))
    METADATA_FILE: str = os.getenv("METADATA_FILE", str(ROOT_DIR / "UCSF-PDGM-metadata_v5-processed.xlsx"))
    GUIDELINES_DIR: str = os.getenv("GUIDELINES_DIR", str(ROOT_DIR / "data" / "guidelines_pdf"))
    
    # Vector store configuration
    CHROMA_DB_DIR: str = os.getenv("CHROMA_DB_DIR", str(ROOT_DIR / "vector_store" / "chroma"))
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "radigenrag_guidelines")
    DATABASE_URL: str = os.getenv("DATABASE_URL", f"sqlite:///{ROOT_DIR / 'vector_store' / 'radigenrag.db'}")
    
    # API Keys
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    
    # LLM Settings
    PRIMARY_LLM_PROVIDER: str = os.getenv("PRIMARY_LLM_PROVIDER", "google")
    PRIMARY_LLM_MODEL: str = os.getenv("PRIMARY_LLM_MODEL", "gemini-1.5-flash")
    FALLBACK_LLM_MODEL: str = os.getenv("FALLBACK_LLM_MODEL", "gemini-1.5-pro")
    OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
    OPENROUTER_FALLBACK_MODEL: str = os.getenv("OPENROUTER_FALLBACK_MODEL", "qwen/qwen-2.5-72b-instruct:free")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "1500"))
    
    def get_embedding_provider(self) -> str:
        """
        Determines active embedding provider based on available API keys.
        Priority:
        1. OpenAI ('text-embedding-3-small') if OPENAI_API_KEY is set and valid
        2. Google AI Studio ('text-embedding-004') if GOOGLE_API_KEY is set
        """
        if self.OPENAI_API_KEY and not self.OPENAI_API_KEY.startswith("your-") and not self.OPENAI_API_KEY.startswith("sk-or-v1-"):
            return "openai"
        elif self.GOOGLE_API_KEY and not self.GOOGLE_API_KEY.startswith("your-"):
            return "google"
        elif self.OPENAI_API_KEY and not self.OPENAI_API_KEY.startswith("your-"):
            # Try OpenAI even if prefix is unusual
            return "openai"
        else:
            return "google" if self.GOOGLE_API_KEY else "openai"

settings = Settings()

