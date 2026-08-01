import streamlit as st
import tempfile
import os

from utils.pdf_processor import extract_text, chunk_text
from utils.vector_store import VectorStore, load_embedding_model
from utils.gemini_client import get_client, generate_answer_stream

st.set_page_config(page_title="Chat With Your Documents", layout="wide")
st.title("📚 Chat With Your Documents")
st.caption("Upload PDF, DOCX, or TXT files, then ask questions. Answers are grounded in your documents using RAG (Retrieval-Augmented Generation).")

# --- Sidebar: API key + uploads ---
st.sidebar.header("Setup")
api_key = st.sidebar.text_input("Gemini API Key", type="password", help="Get a free key at aistudio.google.com")

uploaded_files = st.sidebar.file_uploader(
    "Upload documents", type=["pdf", "docx", "txt"], accept_multiple_files=True
)

process_button = st.sidebar.button("Process Documents")

# --- Session state setup ---
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


@st.cache_resource
def get_model():
    return load_embedding_model()


# --- Process uploaded documents ---
if process_button:
    if not uploaded_files:
        st.sidebar.warning("Please upload at least one PDF first.")
    else:
        with st.spinner("Reading and indexing documents..."):
            model = get_model()
            store = VectorStore(model)

            for file in uploaded_files:
                suffix = os.path.splitext(file.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(file.read())
                    tmp_path = tmp.name
                try:
                    text = extract_text(tmp_path)
                    chunks = chunk_text(text)
                    if chunks:
                        store.add_documents(chunks, file.name)
                except Exception as e:
                    st.sidebar.error(f"Could not process {file.name}: {e}")
                finally:
                    os.remove(tmp_path)

            st.session_state.vector_store = store
            st.session_state.processed_files = [f.name for f in uploaded_files]
            st.session_state.messages = []  # reset chat on new documents

        st.sidebar.success(f"Processed {len(st.session_state.processed_files)} document(s)")

if st.session_state.processed_files:
    st.sidebar.markdown("**Loaded documents:**")
    for name in st.session_state.processed_files:
        st.sidebar.markdown(f"- {name}")

if st.session_state.messages:
    if st.sidebar.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

# --- Chat interface ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about your documents...")

if question:
    if not api_key:
        st.error("Please enter your Gemini API key in the sidebar first.")
    elif st.session_state.vector_store is None:
        st.error("Please upload and process at least one document first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching documents..."):
                    retrieved = st.session_state.vector_store.search(question, top_k=4)
                    client = get_client(api_key)

                stream = generate_answer_stream(
                    client, question, retrieved, st.session_state.messages
                )
                answer = st.write_stream(stream)

                with st.expander("📄 Sources used"):
                    for r in retrieved:
                        st.markdown(f"**{r['source']}** (relevance: {r['score']:.2f})")
                        st.caption(r["text"][:300] + "...")

                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"Something went wrong: {e}")
