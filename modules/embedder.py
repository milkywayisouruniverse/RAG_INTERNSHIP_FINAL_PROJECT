from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

EMBED = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

def create_store(chunks):
    db = Chroma.from_documents(chunks, EMBED, persist_directory='chroma_db')
    db.persist()
    return db

def load_store():
    return Chroma(persist_directory='chroma_db', embedding_function=EMBED)