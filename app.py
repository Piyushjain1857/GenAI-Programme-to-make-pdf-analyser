import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import (
    PyPDFDirectoryLoader,
    PyPDFLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
PDF_FOLDER = os.getenv("PDF_FOLDER", "./pdfs")

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=API_KEY,
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=API_KEY,
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

@st.cache_resource(show_spinner="Building index...")
def build_vectorstore(folder):
    docs = PyPDFDirectoryLoader(folder).load()
    chunks = splitter.split_documents(docs)

    if not chunks:
        return FAISS.from_texts(
            texts=["Temporary placeholder document"],
            embedding=embeddings,
        )

    return FAISS.from_documents(chunks, embeddings)

st.title("📄 PDF RAG POC")

Path(PDF_FOLDER).mkdir(parents=True, exist_ok=True)

store = build_vectorstore(PDF_FOLDER)  # built once on startup (cached)

# ---- Upload a PDF: save to the predefined folder and add it to the vector DB ----

st.session_state.setdefault("added", set())

uploaded = st.file_uploader(
    "Add a PDF to the knowledge base",
    type="pdf",
)

if uploaded and uploaded.name not in st.session_state["added"]:
    dest = Path(PDF_FOLDER) / uploaded.name
    dest.write_bytes(uploaded.getvalue())

    new_docs = splitter.split_documents(
        PyPDFLoader(str(dest)).load()
    )

    store.add_documents(new_docs)  # update vector DB in place

    st.session_state["added"].add(uploaded.name)

    st.success(
        f"Added '{uploaded.name}' ({len(new_docs)} chunks) to the index."
    )

# ---- Query ----

query = st.text_input("Ask a question about your PDFs")

if query:
    docs = store.similarity_search(query, k=4)
    if not docs:
        st.warning("No documents found in the knowledge base. Please upload a PDF first.")
        st.stop()
    context = "\n\n".join(d.page_content for d in docs)
    answer = llm.invoke(
        f"Answer using only this context:\n\n{context}\n\nQuestion: {query}"
    )
    st.write(answer.content)