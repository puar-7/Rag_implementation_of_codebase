import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Local model, fast and good
    LLM_MODEL = "deepseek/deepseek-chat-v3.1:free" # Can upgrade to gpt-4 if needed
    MAX_TOKENS = 4000
    CHUNK_OVERLAP = 200
    TOP_K_RESULTS = 5
