# Model loading utilities

import streamlit as st
import whisper
import easyocr
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel
from gpt4all import GPT4All
from config import MODELS_CONFIG
from device_setup import setup_device


@st.cache_resource
def load_models():
    """
    Load all required models for multimodal processing
    Returns: text_encoder, clip_model, clip_processor, whisper_model, ocr_reader, llm, device, has_gpu
    """
    try:
        device, has_gpu = setup_device()

        # text embedding model
        print("Loading text encoder...")
        text_encoder = SentenceTransformer(MODELS_CONFIG["text_encoder"], device=device)

        # CLIP model
        print("Loading CLIP...")
        clip_model_name = MODELS_CONFIG["clip_model"]
        clip_model = CLIPModel.from_pretrained(clip_model_name).to(device)
        clip_processor = CLIPProcessor.from_pretrained(clip_model_name)

        # Whisper
        print("Loading Whisper...")
        whisper_size = MODELS_CONFIG["whisper_small"] if has_gpu else MODELS_CONFIG["whisper_base"]
        whisper_model = whisper.load_model(whisper_size, device=device)

        # OCR
        print("Loading OCR...")
        ocr_reader = easyocr.Reader(['en'], gpu=has_gpu)

        # local LLM
        print("Loading LLM...")
        llm_model = MODELS_CONFIG["llm_model"]
        llm = GPT4All(llm_model, device='cpu')  # GPT4All runs on CPU coz my PC can't handle

        print("All models loaded successfully!")
        return text_encoder, clip_model, clip_processor, whisper_model, ocr_reader, llm, device, has_gpu
        
    except Exception as e:
        st.error(f"Error loading models: {e}")
        print(f"Error loading models: {e}")
        return None, None, None, None, None, None, None, False


def get_model_info():
    """Get information about loaded models"""
    return {
        "text_encoder": MODELS_CONFIG["text_encoder"],
        "clip_model": MODELS_CONFIG["clip_model"],
        "llm_model": MODELS_CONFIG["llm_model"],
        "whisper_model": MODELS_CONFIG["whisper_small"]
    }