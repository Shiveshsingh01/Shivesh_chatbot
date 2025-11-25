import os
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from langchain_community.vectorstores import Qdrant
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embedding model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
EMBED_DIM = 384

# Qdrant collection name
COLLECTION_NAME = "langgraph_rag_collection"

# In-Memory Qdrant (Use URL/API key if needed)
qdrant = QdrantClient(":memory:")

# Create collection if missing
if COLLECTION_NAME not in [c.name for c in qdrant.get_collections().collections]:
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE)
    )

def get_retriever():
    vectorstore = Qdrant(
        client=qdrant,
        collection_name=COLLECTION_NAME,
        embeddings=embeddings
    )
    return vectorstore.as_retriever()

def add_document_to_vectorstore(text_content: str):
    """Add document chunks to Qdrant vector store."""
    if not text_content:
        raise ValueError("Document content cannot be empty.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )
    docs = splitter.create_documents([text_content])

    vectorstore = Qdrant(
        client=qdrant,
        collection_name=COLLECTION_NAME,
        embeddings=embeddings
    )
    vectorstore.add_documents(docs)

    print(f"Added {len(docs)} chunks into Qdrant collection '{COLLECTION_NAME}'.")
