# src/vector_store.py
import faiss
import numpy as np
import pickle
import os

def create_vector_store(embeddings, chunks, save_path="../data/vector_store"):
    """
    Creates a FAISS vector store and saves it locally.
    """
    dim = embeddings.shape[1]  # embedding dimension
    index = faiss.IndexFlatL2(dim)  # L2 distance index
    index.add(embeddings)  # add all embeddings to the index

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # Save FAISS index
    faiss.write_index(index, os.path.join(save_path, "faiss_index.index"))

    # Save chunks mapping (so we know which text each embedding corresponds to)
    with open(os.path.join(save_path, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)

    print(f"Vector store saved at {save_path}")

def load_vector_store(save_path="../data/vector_store"):
    """
    Loads FAISS index and chunks mapping.
    """
    index = faiss.read_index(os.path.join(save_path, "faiss_index.index"))
    with open(os.path.join(save_path, "chunks.pkl"), "rb") as f:
        chunks = pickle.load(f)
    return index, chunks

if __name__ == "__main__":
    from create_embeddings import create_embeddings
    from chunk_text import chunk_documents
    from load_documents import load_documents

    # Load documents
    docs = load_documents("../data/documents")
    chunks = chunk_documents(docs)

    # Create embeddings
    embeddings = create_embeddings(chunks)

    # Create and save FAISS vector store
    create_vector_store(embeddings, chunks)
