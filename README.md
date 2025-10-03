# Multimodal RAG Prototype (SIH PS 25231)

This repository contains a prototype implementation for SIH Problem Statement 25231:
Design and build a multimodal Retrieval-Augmented Generation (RAG) system leveraging a Large Language Model (LLM) for OFFLINE mode that can ingest, index, and query diverse data formats such as DOC, PDF, Images, and voice recordings within a unified semantic retrieval framework.

## Prototype overview
A prototype of a **Multimodal Retrieval-Augmented Generation (RAG)** system that supports semantic retrieval and querying across various data types. This system handles **PDF/DOCX documents**, **images**, and **audio files** to enable multimodal retrieval and AI-powered question answering.
The prototype provides an easy-to-use **Streamlit UI** for uploading, processing, and querying your multimodal data.

---

## Features of the Prototype

- **Multimodal Ingestion:**  
  Upload and process PDF, DOCX, image (PNG/JPG/JPEG), and audio (MP3/WAV/OGG/M4A) files.

- **Semantic Embeddings:**  
  Extract text embeddings using a SentenceTransformer model for documents and audio transcriptions, and CLIP embeddings for images.

- **OCR for Images:**  
  Extract text content from images with EasyOCR to enrich searchable content.

- **Audio Transcription:**  
  Convert audio to text using Whisper for inclusion in retrieval.

- **Fast Similarity Search:**  
  Use FAISS with GPU acceleration (if available) for efficient embedding indexing and search.

- **Local LLM Integration:**  
  Generate answers based on retrieved documents using a lightweight local language model (Mistral 7B OpenOrca).

- **Interactive Streamlit UI:**  
  Upload files, ask questions, and view AI-generated answers with citation to source documents.

---

## About the Files in the Repository

| File                  | Purpose                                                                                   |
|-----------------------|-------------------------------------------------------------------------------------------|
| `app.py`              | Streamlit application entrypoint managing UI and user interactions.                       |
| `multimodal_rag.py`   | Core system handling document storage, embeddings, indexing, searching, and answer generation. |
| `document_processor.py` | Utilities for extracting text and embeddings from PDFs, DOCX, images, and audio files.  |
| `models.py`           | Loading pre-trained models (SentenceTransformer, CLIP, Whisper, local LLM) efficiently.    |
| `device_setup.py`     | GPU/CPU detection and GPU memory management utilities.                                   |
| `config.py`           | Centralized configuration variables for models, supported file types, and settings.      |
| `requirements.txt`    | Python dependencies required to run the system.                                          |
| `.gitignore`          | Specifies files and folders excluded from Git version control (e.g., virtual env, data).  |
| `README.md`           | This documentation file.                                                                 |

---

## Installation & Setup

### Prerequisites

- Python 3.8 or higher
- Optional: NVIDIA GPU with CUDA support for acceleration

### Setup Instructions

1. Clone or download the repository:
git clone https://github.com/yourusername/multimodal-rag.git
cd multimodal-rag

2. Create and activate a Python virtual environment:
python -m venv multimodal_rag_env

On Windows
multimodal_rag_env\Scripts\activate

On macOS/Linux
source multimodal_rag_env/bin/activate

3. Install the Python dependencies:
pip install -r requirements.txt


4. (Optional) If you lack a GPU, replace `faiss-gpu` with `faiss-cpu` in `requirements.txt` before installing.

---

## Usage Instructions

1. Start the Streamlit application:

2. In the sidebar, upload your documents (PDF/DOCX), images, or audio files.

3. For each uploaded file, click the corresponding **Process** button to extract embeddings and add to the knowledge base.

4. Enter your question or query in the main input area and click **Search & Answer** to receive relevant results and AI-generated answers.

5. View the retrieved documents and context supporting the answer.

---

## Current Limitations

- **No session memory:** The system does not support conversational continuity across multiple queries.
- **No knowledge graph integration:** Retrieval is purely embedding-based without graph-enhanced reasoning.
- **Smaller quantized LLMs:** Uses lightweight local LLMs rather than large, state-of-the-art models.
- **Limited file format support:** Only PDF, DOCX, images (PNG/JPG/JPEG), and select audio formats supported currently.
- **Basic UI:** The interface is functional but lacks advanced user experience enhancements and mobile support.

---

## Future Work

- **Knowledge Graph Integration:** Enhance retrieval through semantic graphs for richer and more explainable context.
- **Session Memory:** Implement conversational states to enable multi-turn interactive queries.
- **Support for Larger LLMs:** Incorporate more powerful and efficient language models for improved answer quality.
- **Enhanced User Interface:** UI improvements including better visualization, mobile responsiveness, and user customization.
- **Scalable Data Ingestion:** Enable batch and streaming ingestion for very large multimodal datasets.

---
*This is an early prototype submission for SIH PS 25231, intended to showcase feasibility of multimodal RAG in offline mode. Future versions will expand capabilities, improve scalability, and align more fully with the expected solution vision.*
*This project is intended as a learning prototype demonstrating multimodal AI integration, vector search, and local LLM usage in an accessible modular design.*

---
