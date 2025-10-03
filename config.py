# configuration file for Multimodal RAG System

import os
from pathlib import Path

# model configurations
MODELS_CONFIG = {
    "text_encoder": "all-MiniLM-L6-v2",
    "clip_model": "openai/clip-vit-base-patch32",
    "whisper_small": "small",
    "whisper_base": "base",
    "llm_model": "mistral-7b-openorca.Q4_0.gguf"
}

# file type configurations
SUPPORTED_DOCUMENT_TYPES = ['pdf', 'docx']
SUPPORTED_IMAGE_TYPES = ['png', 'jpg', 'jpeg']
SUPPORTED_AUDIO_TYPES = ['mp3', 'wav', 'ogg', 'm4a']

# processing configurations
EMBEDDING_DIMENSIONS = {
    "text": 384,
    "clip_large": 768,
    "clip_base": 512
}

# GPU settings
GPU_MEMORY_FRACTION = 0.7  # Use 70% of GPU memory
FAISS_TEMP_MEMORY = 512 * 1024 * 1024  # 512MB for FAISS GPU operations

# data storage
DATA_DIRECTORY = Path("./rag_data")
DATA_FILES = {
    "documents": "documents.json",
    "metadata": "metadata.json",
    "faiss_index": "faiss_index.bin",
    "embeddings": "embeddings.npy"
}

# generation settings
DEFAULT_TOP_K = 5
MAX_CONTEXT_LENGTH = 300
MAX_CONTENT_PREVIEW = 200
LLM_TEMPERATURE = 0.7

STREAMLIT_CONFIG = {
    "page_title": "Multimodal RAG",
    "layout": "wide"
}