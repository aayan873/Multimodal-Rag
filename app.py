# Streamlit App for Multimodal RAG System

import streamlit as st
import os
from config import (STREAMLIT_CONFIG, SUPPORTED_DOCUMENT_TYPES, SUPPORTED_IMAGE_TYPES, SUPPORTED_AUDIO_TYPES, MODELS_CONFIG)
from multimodal_rag import MultimodalRAG
from device_setup import get_gpu_memory_info, clear_gpu_memory

def main():
    """main Streamlit interface"""
    
    # configure page
    st.set_page_config(page_title=STREAMLIT_CONFIG["page_title"], layout=STREAMLIT_CONFIG["layout"])
    
    st.title("Multimodal RAG System")
    st.markdown("Upload documents, images, and audio files for fast semantic search and AI-powered answers!")

    # initialize RAG system
    if 'rag_system' not in st.session_state:
        with st.spinner("Loading models... This might take a few minutes first time."):
            try:
                st.session_state.rag_system = MultimodalRAG()
                st.success("system loaded successfully!")
            except Exception as e:
                st.error(f"failed to load system: {e}")
                st.stop()

    rag = st.session_state.rag_system

    # display device status
    if rag.has_gpu:
        st.success("GPU acceleration enabled")
    else:
        st.warning("Running on CPU (slower processing)")

    # create layout
    setup_sidebar(rag)
    setup_main_interface(rag)


def setup_sidebar(rag):
    """Setup the sidebar with file upload and knowledge base info"""
    
    with st.sidebar:
        st.markdown('<h1 style="font-size:32px;">File Upload</h1>', unsafe_allow_html=True)
        
        # clear knowledge base button
        if st.button("Clear Knowledge Base", type="secondary"):
            rag.clear_knowledge_base()
            st.success("Knowledge base cleared!")
            st.rerun()

        # GPU memory info
        if rag.has_gpu:
            gpu_used, gpu_total = get_gpu_memory_info()
            if gpu_total > 0:
                st.metric("GPU Memory", f"{gpu_used:.1f}GB / {gpu_total:.1f}GB")
                if st.button("Clear GPU Cache"):
                    clear_gpu_memory()
                    st.success("GPU cache cleared!")

        # document upload section
        st.subheader("Documents")
        uploaded_docs = st.file_uploader(
            "Upload PDF or DOCX files", 
            type=SUPPORTED_DOCUMENT_TYPES, 
            accept_multiple_files=True,
            key="docs"
        )
        
        if uploaded_docs:
            process_uploaded_files(rag, uploaded_docs, "document")

        # image upload section
        st.subheader("Images")
        uploaded_images = st.file_uploader(
            "Upload Images (PNG, JPG, JPEG)", 
            type=SUPPORTED_IMAGE_TYPES, 
            accept_multiple_files=True,
            key="images"
        )
        
        if uploaded_images:
            process_uploaded_files(rag, uploaded_images, "image")

        # audio upload section
        st.subheader("Audio")
        uploaded_audio = st.file_uploader(
            "Upload Audio files", 
            type=SUPPORTED_AUDIO_TYPES, 
            accept_multiple_files=True,
            key="audio"
        )
        
        if uploaded_audio:
            process_uploaded_files(rag, uploaded_audio, "audio")

        # knowledge base stats
        display_knowledge_base_stats(rag)


def process_uploaded_files(rag, uploaded_files, file_category):
    """process uploaded files with progress indication"""
    
    for uploaded_file in uploaded_files:
        file_key = f"{file_category}_{uploaded_file.name}"
        
        if st.button(f"Process {uploaded_file.name}", key=file_key):
            with st.spinner(f"Processing {uploaded_file.name}..."):
                file_type = uploaded_file.name.split('.')[-1].lower()
                success = rag.process_file(uploaded_file, file_type)
                
                if success:
                    st.success(f"{uploaded_file.name} processed successfully!")
                    st.rerun()
                else:
                    st.error(f"Failed to process {uploaded_file.name}")


def display_knowledge_base_stats(rag):
    """Display knowledge base statistics in sidebar"""
    
    st.subheader("Knowledge Base")
    stats = rag.get_stats()
    
    if stats["total"] > 0:
        st.metric("Total Documents", stats["total"])
        
        # Show breakdown by type
        for doc_type, count in stats.items():
            if doc_type != "total":
                st.metric(f"{doc_type.upper()}", count)
                
        # Show recent files
        if rag.metadata:
            st.subheader("Recent Files")
            recent_docs = sorted(rag.metadata, key=lambda x: x['timestamp'], reverse=True)[:5]
            
            for doc in recent_docs:
                with st.expander(f"{doc['filename']} ({doc['type']})"):
                    st.caption(f"Added: {doc['timestamp'][:19]}")
                    st.write(doc['content_preview'])
    else:
        st.info("No documents uploaded yet")


def setup_main_interface(rag):
    """Setup main search and results interface"""
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Ask Questions About Your Documents")
        
        # Query input
        query = st.text_area(
            "Enter your question:", 
            placeholder="e.g., 'What are the key findings?' or 'Show me technical diagrams'",
            height=100
        )
        
        # Action buttons
        col_search, col_clear = st.columns([2, 1])
        with col_search:
            search_button = st.button("Search & Answer", type="primary", use_container_width=True)
        with col_clear:
            clear_button = st.button("Clear Results", use_container_width=True)
        
        # Handle button actions
        if clear_button:
            clear_session_results()
        
        if search_button and query.strip():
            handle_search_query(rag, query)
        
        # Display results
        display_search_results()
    
    with col2:
        display_system_info(rag)


def handle_search_query(rag, query):
    """Handle search query and generate answer"""
    
    with st.spinner("Searching documents..."):
        results = rag.search(query, top_k=5)
        st.session_state.search_results = results
        
        if results:
            with st.spinner("Generating answer..."):
                answer = rag.generate_answer(query, results)
                st.session_state.generated_answer = answer
        else:
            st.session_state.generated_answer = "No relevant documents found for your query."


def display_search_results():
    """Display search results and generated answer"""
    
    # Display generated answer
    if 'generated_answer' in st.session_state:
        st.subheader("Answer")
        st.write(st.session_state.generated_answer)
    
    # Display retrieved documents
    if 'search_results' in st.session_state and st.session_state.search_results:
        st.subheader("Retrieved Documents")
    
        for i, result in enumerate(st.session_state.search_results):
            with st.expander(
                f"[{i+1}] {result['filename']} ({result['type'].upper()}) - "
                f"Similarity: {result['score']:.3f}"
            ):
                st.write("**Content:**")
                content_preview = result['content'][:500]
                if len(result['content']) > 500:
                    content_preview += "..."
                st.write(content_preview)
                
                # Display image if available
                if result['type'] == 'image' and 'image_path' in result:
                    if os.path.exists(result['image_path']):
                        st.image(result['image_path'], caption=result['filename'], use_column_width=True)
                
                st.caption(f"Processed: {result['timestamp'][:19]}")


def display_system_info(rag):
    """Display system information and tips"""
    
    st.header("System Info")
    
    with st.expander("Loaded Models"):
        st.write(f"**Text Encoder:** {MODELS_CONFIG['text_encoder']}")
        st.write(f"**Vision Model:** {MODELS_CONFIG['clip_model']}")
        st.write(f"**Speech Model:** Whisper {MODELS_CONFIG['whisper_small']}")  # or just 'Whisper'
        st.write(f"**LLM:** {MODELS_CONFIG['llm_model']}")
        
    # Usage tips
    with st.expander("Usage Tips"):
        st.write("""
        **Document Types Supported:**
        - PDF and DOCX files
        - PNG, JPG, JPEG images (with OCR)
        - MP3, WAV, OGG, M4A audio files
        
        **Search Tips:**
        - Ask specific questions about your content
        - Use natural language queries
        - Reference specific documents or topics
        
        **Performance:**
        - GPU acceleration speeds up processing
        - Larger files take longer to process
        - Clear GPU cache if running out of memory
        """)
    
    # System stats
    stats = rag.get_stats()
    if stats["total"] > 0:
        st.metric("Knowledge Base Size", f"{stats['total']} documents")


def clear_session_results():
    """Clear search results from session state"""
    if 'search_results' in st.session_state:
        del st.session_state.search_results
    if 'generated_answer' in st.session_state:
        del st.session_state.generated_answer


if __name__ == "__main__":
    main()