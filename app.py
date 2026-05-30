"""Streamlit app — two views: Ingest and Ask."""
import os
import tempfile
import streamlit as st

import config
from ingest import ingest
from query import ask

st.set_page_config(page_title="RAG Stage 1", page_icon="📚", layout="wide")
st.title("📚 RAG Stage 1 — Classic RAG over your docs")

tab_ingest, tab_ask = st.tabs(["Ingest", "Ask"])

# ── Ingest view ──────────────────────────────────────────────────────────────
with tab_ingest:
    st.header("Ingest Documents")
    st.caption("Upload documents, tune chunk size, then click Ingest.")

    uploaded_files = st.file_uploader(
        "Upload files (.txt, .pdf, .md)",
        accept_multiple_files=True,
        type=["txt", "pdf", "md"],
    )

    col1, col2 = st.columns(2)
    with col1:
        chunk_size = st.slider(
            "Chunk size (tokens)",
            min_value=100,
            max_value=2000,
            value=config.CHUNK_SIZE,
            step=50,
            help="Smaller chunks = finer retrieval; larger chunks = more context per hit.",
        )
    with col2:
        chunk_overlap = st.slider(
            "Chunk overlap (tokens)",
            min_value=0,
            max_value=400,
            value=config.CHUNK_OVERLAP,
            step=10,
        )

    if st.button("Ingest", type="primary", disabled=not uploaded_files):
        with tempfile.TemporaryDirectory() as tmp_dir:
            for f in uploaded_files:
                dest = os.path.join(tmp_dir, f.name)
                with open(dest, "wb") as out:
                    out.write(f.getbuffer())

            with st.spinner("Loading → chunking → embedding → storing …"):
                try:
                    n_chunks = ingest(
                        source_dir=tmp_dir,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        persist_dir=config.CHROMA_DIR,
                    )
                    st.success(f"Done! Created {n_chunks} chunks from {len(uploaded_files)} file(s).")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

    st.divider()
    st.subheader("Or ingest sample HR docs")
    if st.button("Ingest sample docs"):
        if not os.path.isdir(config.DOCS_DIR):
            st.warning(f"Sample docs directory `{config.DOCS_DIR}` not found.")
        else:
            with st.spinner("Ingesting sample docs …"):
                try:
                    n = ingest(persist_dir=config.CHROMA_DIR)
                    st.success(f"Done! Created {n} chunks.")
                except Exception as e:
                    st.error(f"Failed: {e}")

# ── Ask view ─────────────────────────────────────────────────────────────────
with tab_ask:
    st.header("Ask a Question")
    st.caption("Each question stands alone — no conversation history (Stage 1).")

    question = st.text_input("Your question", placeholder="What is the leave policy?")

    top_k = st.slider("Retrieved chunks (top-k)", min_value=1, max_value=10, value=config.TOP_K)

    if st.button("Ask", type="primary", disabled=not question.strip()):
        with st.spinner("Retrieving and generating answer …"):
            try:
                result = ask(question, top_k=top_k)
                st.markdown("### Answer")
                st.write(result["answer"])

                with st.expander(f"Sources ({len(result['sources'])} chunks)"):
                    for i, src in enumerate(result["sources"], 1):
                        st.markdown(f"**[{i}] {src['source']}**")
                        st.text(src["content"][:500])
                        st.divider()
            except Exception as e:
                st.error(f"Query failed: {e}")
