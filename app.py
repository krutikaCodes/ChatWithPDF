import os
from typing import BinaryIO, Sequence

import faiss
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# Load values from a local .env file, including GEMINI_API_KEY.
load_dotenv()

GEMINI_MODEL = "gemini-2.5-flash"


@st.cache_resource
def load_embedding_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it across Streamlit reruns."""
    return SentenceTransformer("all-MiniLM-L6-v2")


def extract_text_from_pdf(uploaded_file: BinaryIO) -> str:
    """Extract and combine text from every readable page in an uploaded PDF."""
    reader = PdfReader(uploaded_file)
    page_text: list[str] = []

    for page in reader.pages:
        text = page.extract_text()
        if text:
            page_text.append(text)

    return "\n".join(page_text)


def split_text_into_chunks(
    text: str, chunk_size: int = 500, overlap: int = 50
) -> list[str]:
    """Split text into roughly 500-character chunks with a small overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size.")

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def create_faiss_index(
    chunks: Sequence[str], embedding_model: SentenceTransformer
) -> faiss.IndexFlatL2:
    """Create embeddings for the chunks and store them in a FAISS index."""
    embeddings = embedding_model.encode(chunks)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    embedding_dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(embedding_dimension)
    index.add(embeddings)

    return index


def retrieve_relevant_chunks(
    question: str,
    chunks: Sequence[str],
    index: faiss.IndexFlatL2,
    embedding_model: SentenceTransformer,
    top_k: int = 3,
) -> list[str]:
    """Find the chunks whose embeddings are closest to the question."""
    question_embedding = embedding_model.encode([question])
    question_embedding = np.asarray(question_embedding, dtype=np.float32)

    number_to_retrieve = min(top_k, len(chunks))
    _, indices = index.search(question_embedding, number_to_retrieve)

    return [chunks[int(index_position)] for index_position in indices[0]]


def get_gemini_api_key() -> str:
    """Read the Gemini API key from environment variables."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    if api_key:
        return api_key

    if os.getenv("OPENAI_API_KEY"):
        raise ValueError(
            "Found OPENAI_API_KEY, but this app is configured for Gemini. "
            "Add GEMINI_API_KEY to your .env file instead."
        )

    raise ValueError(
        "GEMINI_API_KEY was not found. Add it to a .env file and restart the app."
    )


def generate_answer(question: str, relevant_chunks: Sequence[str]) -> str:
    """Ask Gemini to answer using only the retrieved PDF context."""
    api_key = get_gemini_api_key()
    context = "\n\n---\n\n".join(relevant_chunks)
    prompt = (
        "Answer the question using only the provided PDF context. "
        "If the context does not contain the answer, say that you could not "
        "find the answer in the PDF.\n\n"
        f"PDF context:\n{context}\n\nQuestion: {question}"
    )

    with genai.Client(api_key=api_key) as client:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return response.text


def process_uploaded_pdf(
    uploaded_file: BinaryIO,
) -> tuple[list[str], faiss.IndexFlatL2]:
    """Run the PDF extraction, chunking, embedding, and indexing steps."""
    text = extract_text_from_pdf(uploaded_file)
    if not text.strip():
        raise ValueError(
            "No readable text was found. The PDF may contain scanned images."
        )

    chunks = split_text_into_chunks(text)
    embedding_model = load_embedding_model()
    index = create_faiss_index(chunks, embedding_model)

    return chunks, index


def main() -> None:
    """Build the Streamlit user interface."""
    st.set_page_config(page_title="Chat with PDF")
    st.title("Chat with PDF")
    st.write("Upload a PDF, then ask questions about its contents.")
    st.caption(f"Answer model: Gemini `{GEMINI_MODEL}`")

    if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
        st.info(
            "Add `GEMINI_API_KEY=your_key_here` to your `.env` file before asking "
            "questions. You can create a free key in Google AI Studio."
        )

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file is not None:
        # This ID lets us detect when the user uploads a different file.
        uploaded_file_id = f"{uploaded_file.name}-{uploaded_file.size}"

        if st.session_state.get("uploaded_file_id") != uploaded_file_id:
            try:
                with st.spinner("Reading and indexing your PDF..."):
                    chunks, index = process_uploaded_pdf(uploaded_file)
                    st.session_state["chunks"] = chunks
                    st.session_state["faiss_index"] = index
                    st.session_state["uploaded_file_id"] = uploaded_file_id
            except Exception as error:
                st.error(f"Could not process the PDF: {error}")
                return

        st.success(
            f"PDF uploaded and processed successfully. "
            f"Created {len(st.session_state['chunks'])} text chunks."
        )

        question = st.text_input("Ask a question about the PDF")

        if st.button("Get answer", type="primary"):
            if not question.strip():
                st.warning("Please enter a question first.")
            else:
                try:
                    with st.spinner("Searching the PDF and generating an answer..."):
                        model = load_embedding_model()
                        relevant_chunks = retrieve_relevant_chunks(
                            question,
                            st.session_state["chunks"],
                            st.session_state["faiss_index"],
                            model,
                        )
                        answer = generate_answer(question, relevant_chunks)

                    st.subheader("Answer")
                    st.write(answer)
                except Exception as error:
                    st.error(f"Could not generate an answer: {error}")


if __name__ == "__main__":
    main()

