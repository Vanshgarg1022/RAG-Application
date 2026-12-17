import os
import streamlit as st
from rvitm_rag import (
    PDF_PATH,
    build_chunks,
    extract_pdf_pages,
    generate_answer,
    retrieve_chunks,
)

# Page Config
st.set_page_config(
    page_title="RVITM College Info RAG Assistant",
    page_icon="🎓",
    layout="wide"
)

# Cache PDF processing so it only runs once at startup
@st.cache_resource
def load_rag_chunks():
    pages = extract_pdf_pages(PDF_PATH)
    chunks = build_chunks(pages)
    return pages, chunks

st.title("🎓 RVITM Information Assistant")
st.caption("Ask questions about courses, admissions, and college info powered by RAG & Groq")

# Check Groq API Key
if not os.environ.get("GROQ_API_KEY"):
    api_key_input = st.sidebar.text_input("Enter Groq API Key:", type="password")
    if api_key_input:
        os.environ["GROQ_API_KEY"] = api_key_input
    else:
        st.warning("⚠️ Please provide a GROQ_API_KEY in your environment or sidebar to ask questions.")

# Sidebar Controls
with st.sidebar:
    st.header("⚙️ Retrieval Settings")
    top_k = st.slider("Number of retrieved chunks (Top K):", min_value=1, max_value=8, value=3)
    st.markdown("---")
    st.info("ℹ️ Built on top of `rvitm_rag.py` using sentence-transformers & Groq.")

# Initialize RAG Pipeline
with st.spinner("Indexing RVITM PDF Document..."):
    try:
        pages, chunks = load_rag_chunks()
        st.sidebar.success(f"✅ Loaded {len(pages)} pages ({len(chunks)} chunks).")
    except Exception as e:
        st.error(f"Error loading PDF: {e}")
        st.stop()

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "retrieved_sources" in msg:
            with st.expander("📌 Retrieved PDF Sources"):
                for chunk, score in msg["retrieved_sources"]:
                    st.write(f"**Page {chunk.page_number}** *(Similarity: {score:.3f})*")
                    st.caption(chunk.text)

# Chat Input
if prompt := st.chat_input("Ask something about RVITM (e.g., Which academic degrees are offered?)..."):
    if not os.environ.get("GROQ_API_KEY"):
        st.error("Please enter a GROQ_API_KEY first!")
        st.stop()

    # Append & render User message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Perform Retrieval & Answer Generation
    with st.chat_message("assistant"):
        with st.spinner("Searching document & generating answer..."):
            retrieved_chunks, dim = retrieve_chunks(prompt, chunks, top_k=top_k)
            answer = generate_answer(prompt, retrieved_chunks)

        st.markdown(answer)

        with st.expander("📌 Retrieved PDF Sources"):
            for chunk, score in retrieved_chunks:
                st.write(f"**Page {chunk.page_number}** *(Similarity: {score:.3f})*")
                st.caption(chunk.text)

    # Store Assistant response in session history
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "retrieved_sources": retrieved_chunks
    })