# app/db/chroma_client.py
import chromadb

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "breast_cancer_trials"

client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

__all__ = ["collection"]