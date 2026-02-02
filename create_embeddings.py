# src/create_embeddings.py
from sentence_transformers import SentenceTransformer
import numpy as np

def create_embeddings(chunks, model_name="all-MiniLM-L6-v2"):
    """
    Converts text chunks into embeddings using SentenceTransformers.
    Returns a numpy array of embeddings.
    """
    model = SentenceTransformer(model_name)
    embeddings = model.encode(chunks, show_progress_bar=True)
    return np.array(embeddings)

if __name__ == "__main__":
    from chunk_text import chunk_documents
    from load_documents import load_documents

    # Load documents
    docs = load_documents("../data/documents")

    # Split into chunks
    chunks = chunk_documents(docs)

    # Create embeddings
    embeddings = create_embeddings(chunks)
    print(f"Created embeddings of shape: {embeddings.shape}")

    # Optional: print first embedding vector (just to check)
    print("First embedding vector preview:", embeddings[0][:10])
