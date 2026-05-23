import os
import logging
from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)

from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

def log_debug_message(message):
    logger.debug(f"[model_router] {message}")

def get_model(task: str):
    """Return ChatOpenAI configured for DeepSeek. All tasks share one model."""
    return ChatOpenAI(
        temperature=0,
        model=os.getenv("MODEL_NAME", "deepseek-chat"),
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com"),
    )

def get_classifier_model():
    logger.debug("Loading classifier model")
    return get_model("classifier")

def get_embeddings_model():
    """Use HuggingFace sentence-transformers for CPU embedding."""
    hf_endpoint = os.getenv("HF_ENDPOINT")
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    logger.debug(f"HuggingFaceEmbeddings initialized: {model_name}")
    return HuggingFaceEmbeddings(model_name=model_name)
