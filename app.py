import os
import streamlit as st
from dotenv import load_dotenv

from modules.loader import load_pdf
from modules.chunker import chunk_docs
from modules.embedder import create_store, load_store
from modules.retriever import retrieve_context
from modules.workflow import build_graph

# Load environment variables
load_dotenv()

# Page Config
st.set_page_config(
    page_title="RAG Support Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAG Customer Support Assistant")
st.caption("Powered by Groq + LangGraph + ChromaDB")

PDF_PATH = "data/knowledgebase.pdf"

# Setup Vector DB
@st.cache_resource
def setup_database():
    if os.path.exists("chroma_db") and os.listdir("chroma_db"):
        return load_store()

    docs = load_pdf(PDF_PATH)
    chunks = chunk_docs(docs)
    return create_store(chunks)

# Load DB + Graph
db = setup_database()
graph = build_graph()

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    st.success("Groq API Connected")
    st.info("Model handled inside workflow.py")

# Main Input
query = st.text_input("Ask your customer support question:")

if st.button("Submit") and query:
    with st.spinner("Thinking..."):
        context = retrieve_context(db, query)

        result = graph.invoke({
            "query": query,
            "context": context,
            "response": "",
            "escalate": False
        })

    st.subheader("📌 Response")
    st.write(result["response"])

    with st.expander("📄 Retrieved Context"):
        st.write(context)