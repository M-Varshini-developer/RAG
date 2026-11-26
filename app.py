import re
import hashlib
import os
import time

import streamlit as st
import chromadb
import fitz
import numpy as np

from google import genai
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Faithful RAG",
    page_icon="📚",
    layout="wide"
)

# ==========================================================
# 2. GEMINI API
# ==========================================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if api_key:
    client = genai.Client(api_key=api_key)
else:
    client = None

# ==========================================================
# 3. CHROMADB
# ==========================================================

chroma_client = chromadb.PersistentClient(path="./chroma_db")

collection = chroma_client.get_or_create_collection(
    name="pdf_chunks"
)

fixed_collection = chroma_client.get_or_create_collection(
    name="fixed_chunks"
)

# ==========================================================
# 4. APPLICATION UI
# ==========================================================

st.title("📚 Faithful RAG")

st.subheader(
    "Adaptive Semantic Chunking and Hybrid Retrieval"
)

st.write(
    "Compare fixed-size chunking with meaning-based "
    "semantic chunking and retrieval."
)

# ==========================================================
# 5. SETTINGS
# ==========================================================

FIXED_CHUNK_SIZE = 500
FIXED_OVERLAP = 100

SEMANTIC_MIN_SIZE = 150
SEMANTIC_MAX_SIZE = 900

SIMILARITY_THRESHOLD = 0.55

TOP_K = 3

# ==========================================================
# 6. EMBEDDING MODEL
# ==========================================================

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# ==========================================================
# 7. FIXED CHUNKING
# ==========================================================

def create_fixed_chunks(
    text,
    chunk_size=500,
    overlap=100
):

    text = text.strip()

    chunks = []

    if not text:
        return chunks

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append(chunk_text)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


# ==========================================================
# 8. SENTENCE SPLITTING
# ==========================================================

def split_sentences(text):

    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    sentences = re.split(
        r'(?<=[.!?])\s+',
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


# ==========================================================
# 9. SEMANTIC CHUNKING
# ==========================================================

def create_semantic_chunks(
    text,
    model,
    min_size=150,
    max_size=900,
    similarity_threshold=0.55
):

    sentences = split_sentences(text)

    if not sentences:
        return []

    embeddings = model.encode(
        sentences,
        normalize_embeddings=True
    )

    chunks = []

    current_sentences = [sentences[0]]

    current_size = len(sentences[0])

    for i in range(1, len(sentences)):

        previous_embedding = embeddings[i - 1]

        current_embedding = embeddings[i]

        similarity = float(
            np.dot(
                previous_embedding,
                current_embedding
            )
        )

        next_sentence = sentences[i]

        next_size = len(next_sentence)

        exceeds_maximum = (
            current_size + next_size > max_size
        )

        topic_change = (
            similarity < similarity_threshold
            and current_size >= min_size
        )

        if exceeds_maximum or topic_change:

            chunks.append({
                "text": " ".join(current_sentences),
                "boundary_similarity": round(similarity, 3)
            })

            current_sentences = [next_sentence]

            current_size = next_size

        else:

            current_sentences.append(next_sentence)

            current_size += next_size

    # Add the final chunk

    if current_sentences:

        chunks.append({
            "text": " ".join(current_sentences),
            "boundary_similarity": None
        })

    return chunks


# ==========================================================
# 10. GEMINI ANSWER FUNCTION
# ==========================================================

def generate_answer(context, question):

    if not client:
        return "GEMINI_API_KEY missing. Check your .env file."

    prompt = f"""
You are a helpful PDF question-answering assistant.

Answer the question using ONLY the context provided below.

Do not use outside knowledge.

If the answer is not found in the context,
say exactly:
"The answer is not available in the uploaded PDF."

Give a clear and simple answer.

CONTEXT:
{context}

QUESTION:
{question}
"""

    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt
    )

    return response.text


# ==========================================================
# 11. TEST GEMINI API
# ==========================================================

with st.expander("🧪 Test Gemini API"):

    if st.button("Test Gemini API"):

        if client:

            try:

                test_response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents="Say Hello in one sentence."
                )

                st.success("Gemini API is working!")

                st.write(test_response.text)

            except Exception as e:

                st.warning(
                    f"Gemini is temporarily unavailable: {e}"
                )

        else:

            st.error(
                "GEMINI_API_KEY not found in .env file"
            )


# ==========================================================
# 12. PDF UPLOAD
# ==========================================================

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    # Create unique ID for uploaded PDF

    pdf_id = hashlib.md5(
        uploaded_file.getvalue()
    ).hexdigest()

    # Extract PDF text

    try:

        pdf_document = fitz.open(
            stream=uploaded_file.getvalue(),
            filetype="pdf"
        )

        extracted_pages = []

        for page_number, page in enumerate(
            pdf_document,
            start=1
        ):

            extracted_pages.append({
                "page": page_number,
                "text": page.get_text("text").strip()
            })

        pdf_document.close()

    except Exception as e:

        st.error(f"PDF reading error: {e}")

        st.stop()

    total_text = "\n\n".join(
        page["text"]
        for page in extracted_pages
    )

    # ------------------------------------------------------
    # PDF INFORMATION
    # ------------------------------------------------------

    st.success("PDF extracted successfully!")

    st.write("**File:**", uploaded_file.name)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total pages",
        len(extracted_pages)
    )

    col2.metric(
        "Total characters",
        len(total_text)
    )

    col3.metric(
        "File size",
        f"{uploaded_file.size / 1024:.2f} KB"
    )

    if not total_text.strip():

        st.warning(
            "No readable text found in this PDF. "
            "It may be a scanned PDF."
        )

        st.stop()

    # ======================================================
    # 13. LOAD EMBEDDING MODEL
    # ======================================================

    with st.spinner("Loading embedding model..."):

        embedding_model = load_embedding_model()

    st.success("Embedding model loaded!")

    # ======================================================
    # 14. CREATE FIXED CHUNKS
    # ======================================================

    fixed_chunks = []

    for page in extracted_pages:

        page_chunks = create_fixed_chunks(
            page["text"],
            FIXED_CHUNK_SIZE,
            FIXED_OVERLAP
        )

        for chunk_text in page_chunks:

            fixed_chunks.append({
                "page": page["page"],
                "text": chunk_text
            })

    # ======================================================
    # 15. CREATE SEMANTIC CHUNKS
    # ======================================================

    semantic_chunks = []

    with st.spinner("Creating semantic chunks..."):

        for page in extracted_pages:

            page_chunks = create_semantic_chunks(
                page["text"],
                embedding_model,
                SEMANTIC_MIN_SIZE,
                SEMANTIC_MAX_SIZE,
                SIMILARITY_THRESHOLD
            )

            for chunk in page_chunks:

                semantic_chunks.append({
                    "page": page["page"],
                    "text": chunk["text"],
                    "boundary_similarity": chunk[
                        "boundary_similarity"
                    ]
                })

    st.success("Fixed and semantic chunks created!")

    # ======================================================
    # 16. PREPARE TEXTS
    # ======================================================

    fixed_texts = [
        chunk["text"]
        for chunk in fixed_chunks
    ]

    semantic_texts = [
        chunk["text"]
        for chunk in semantic_chunks
    ]

    # ======================================================
    # 17. GENERATE FIXED EMBEDDINGS
    # ======================================================

    with st.spinner("Generating fixed chunk embeddings..."):

        fixed_embeddings = embedding_model.encode(
            fixed_texts,
            normalize_embeddings=True
        )

    st.success("Fixed embeddings generated!")

    # ======================================================
    # 18. GENERATE SEMANTIC EMBEDDINGS
    # ======================================================

    with st.spinner("Generating semantic chunk embeddings..."):

        semantic_embeddings = embedding_model.encode(
            semantic_texts,
            normalize_embeddings=True
        )

    st.success("Semantic embeddings generated!")

    # ======================================================
    # 19. STORE FIXED CHUNKS IN CHROMADB
    # ======================================================

    try:

        fixed_collection.delete(
            where={"pdf_id": pdf_id}
        )

    except Exception:
        pass

    fixed_collection.upsert(
        ids=[
            f"fixed_{pdf_id}_{i}"
            for i in range(len(fixed_texts))
        ],
        documents=fixed_texts,
        embeddings=fixed_embeddings.tolist(),
        metadatas=[
            {
                "pdf_id": pdf_id,
                "page": chunk["page"],
                "chunk_type": "fixed"
            }
            for chunk in fixed_chunks
        ]
    )

    st.success(
        f"{len(fixed_texts)} fixed chunks stored!"
    )

    # ======================================================
    # 20. STORE SEMANTIC CHUNKS IN CHROMADB
    # ======================================================

    try:

        collection.delete(
            where={"pdf_id": pdf_id}
        )

    except Exception:
        pass

    collection.upsert(
        ids=[
            f"semantic_{pdf_id}_{i}"
            for i in range(len(semantic_texts))
        ],
        documents=semantic_texts,
        embeddings=semantic_embeddings.tolist(),
        metadatas=[
            {
                "pdf_id": pdf_id,
                "page": chunk["page"],
                "chunk_type": "semantic"
            }
            for chunk in semantic_chunks
        ]
    )

    st.success(
        f"{len(semantic_texts)} semantic chunks stored!"
    )

    # ======================================================
    # 21. EMBEDDING INFORMATION
    # ======================================================

    with st.expander("🧠 Embedding Information"):

        st.write(
            "Embedding Model: all-MiniLM-L6-v2"
        )

        st.write(
            "Fixed embedding count:",
            len(fixed_embeddings)
        )

        st.write(
            "Semantic embedding count:",
            len(semantic_embeddings)
        )

        st.write(
            "Embedding dimensions:",
            fixed_embeddings.shape[1]
        )

        st.write("Sample fixed embedding:")

        st.write(fixed_embeddings[0][:10])

    # ======================================================
    # 22. SEARCH INPUT
    # ======================================================

    st.divider()

    st.subheader("🔍 Ask Questions from Your PDF")

    user_query = st.text_input(
        "Enter your question"
    )

    # ======================================================
    # 23. RETRIEVAL + TIME MEASUREMENT
    # ======================================================

    if user_query.strip():

        with st.spinner("Searching relevant chunks..."):

            # Measure query embedding time

            query_embedding_start = time.perf_counter()

            query_embedding = embedding_model.encode(
                [user_query],
                normalize_embeddings=True
            )

            query_embedding_time = (
                time.perf_counter() - query_embedding_start
            )

            # ----------------------------------------------
            # FIXED RETRIEVAL
            # ----------------------------------------------

            fixed_start = time.perf_counter()

            fixed_results = fixed_collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=min(TOP_K, len(fixed_texts)),
                where={"pdf_id": pdf_id}
            )

            fixed_time = (
                time.perf_counter() - fixed_start
            )

            # ----------------------------------------------
            # SEMANTIC RETRIEVAL
            # ----------------------------------------------

            semantic_start = time.perf_counter()

            semantic_results = collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=min(TOP_K, len(semantic_texts)),
                where={"pdf_id": pdf_id}
            )

            semantic_time = (
                time.perf_counter() - semantic_start
            )

        # ==================================================
        # 24. DISPLAY RETRIEVAL COMPARISON
        # ==================================================

        st.divider()

        st.header("📊 Retrieval Comparison")

        fixed_tab, semantic_tab = st.tabs(
            ["Fixed Retrieval", "Semantic Retrieval"]
        )

        # ----------------------------------------------
        # FIXED RESULTS
        # ----------------------------------------------

        with fixed_tab:

            st.subheader("Fixed-size Retrieval Results")

            for i, (doc, distance, metadata) in enumerate(
                zip(
                    fixed_results["documents"][0],
                    fixed_results["distances"][0],
                    fixed_results["metadatas"][0]
                ),
                start=1
            ):

                st.markdown(f"### Chunk {i}")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Distance",
                    f"{distance:.4f}"
                )

                col2.metric(
                    "Source Page",
                    metadata["page"]
                )

                st.caption("Lower distance = closer match")

                st.write(doc)

                st.divider()

        # ----------------------------------------------
        # SEMANTIC RESULTS
        # ----------------------------------------------

        with semantic_tab:

            st.subheader("Semantic Retrieval Results")

            for i, (doc, distance, metadata) in enumerate(
                zip(
                    semantic_results["documents"][0],
                    semantic_results["distances"][0],
                    semantic_results["metadatas"][0]
                ),
                start=1
            ):

                st.markdown(f"### Chunk {i}")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Distance",
                    f"{distance:.4f}"
                )

                col2.metric(
                    "Source Page",
                    metadata["page"]
                )

                st.caption("Lower distance = closer match")

                st.write(doc)

                st.divider()

        # ==================================================
        # 25. RETRIEVAL PERFORMANCE DASHBOARD
        # ==================================================

        st.header("⏱️ Retrieval Performance")

        time_col1, time_col2, time_col3 = st.columns(3)

        time_col1.metric(
            "Fixed Retrieval Time",
            f"{fixed_time:.6f} sec"
        )

        time_col2.metric(
            "Semantic Retrieval Time",
            f"{semantic_time:.6f} sec"
        )

        time_col3.metric(
            "Query Embedding Time",
            f"{query_embedding_time:.6f} sec"
        )

        # Retrieval speed comparison

        if fixed_time < semantic_time:

            st.info(
                "Fixed retrieval was faster for this query."
            )

        elif semantic_time < fixed_time:

            st.info(
                "Semantic retrieval was faster for this query."
            )

        else:

            st.info(
                "Both retrieval methods took approximately the same time."
            )

        st.caption(
            "Retrieval time measures ChromaDB search only. "
            "Query embedding time is displayed separately."
        )

        # ==================================================
        # 26. GEMINI ANSWER COMPARISON
        # ==================================================

        st.header("🤖 AI Answer Comparison")

        fixed_context = "\n\n".join(
            fixed_results["documents"][0]
        )

        semantic_context = "\n\n".join(
            semantic_results["documents"][0]
        )

        col1, col2 = st.columns(2)

        # ----------------------------------------------
        # FIXED ANSWER
        # ----------------------------------------------

        with col1:

            st.subheader("📦 Fixed Chunking Answer")

            with st.spinner("Generating Fixed answer..."):

                try:

                    fixed_answer = generate_answer(
                        fixed_context,
                        user_query
                    )

                    st.write(fixed_answer)

                except Exception as e:

                    st.warning(
                        f"Fixed answer generation failed: {e}"
                    )

        # ----------------------------------------------
        # SEMANTIC ANSWER
        # ----------------------------------------------

        with col2:

            st.subheader("🧠 Semantic Chunking Answer")

            with st.spinner("Generating Semantic answer..."):

                try:

                    semantic_answer = generate_answer(
                        semantic_context,
                        user_query
                    )

                    st.write(semantic_answer)

                except Exception as e:

                    st.warning(
                        f"Semantic answer generation failed: {e}"
                    )

    # ======================================================
    # 27. CHUNKING COMPARISON DASHBOARD
    # ======================================================

    st.divider()

    st.header("📈 Chunking Statistics")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Fixed Chunks",
        len(fixed_chunks)
    )

    col2.metric(
        "Semantic Chunks",
        len(semantic_chunks)
    )

    avg_fixed_size = (
        int(np.mean([len(c["text"]) for c in fixed_chunks]))
        if fixed_chunks else 0
    )

    avg_semantic_size = (
        int(np.mean([len(c["text"]) for c in semantic_chunks]))
        if semantic_chunks else 0
    )

    col3.metric(
        "Avg Semantic Chunk Size",
        f"{avg_semantic_size} chars"
    )

    st.write(
        f"**Average fixed chunk size:** "
        f"{avg_fixed_size} characters"
    )

    st.write(
        f"**Average semantic chunk size:** "
        f"{avg_semantic_size} characters"
    )

    # ======================================================
    # 28. CHUNK VIEWER
    # ======================================================

    fixed_tab, semantic_tab = st.tabs(
        ["📦 Fixed Chunks", "🧠 Semantic Chunks"]
    )

    # ----------------------------------------------
    # FIXED CHUNK VIEWER
    # ----------------------------------------------

    with fixed_tab:

        st.subheader("Fixed-size Chunks")

        for i, chunk in enumerate(fixed_chunks, start=1):

            with st.expander(
                f"Chunk {i} | Page {chunk['page']} | "
                f"{len(chunk['text'])} characters"
            ):

                st.write(chunk["text"])

    # ----------------------------------------------
    # SEMANTIC CHUNK VIEWER
    # ----------------------------------------------

    with semantic_tab:

        st.subheader("Adaptive Semantic Chunks")

        for i, chunk in enumerate(semantic_chunks, start=1):

            similarity = chunk["boundary_similarity"]

            similarity_text = (
                f"Boundary Similarity: {similarity}"
                if similarity is not None
                else "Final Chunk"
            )

            with st.expander(
                f"Chunk {i} | Page {chunk['page']} | "
                f"{len(chunk['text'])} characters | {similarity_text}"
            ):

                st.write(chunk["text"])

                if similarity is not None:

                    st.caption(
                        f"Boundary similarity: {similarity}"
                    )

else:

    st.info("Upload a PDF to begin.")