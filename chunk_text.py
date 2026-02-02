from langchain.text_splitter import RecursiveCharacterTextSplitter

def chunk_documents(documents, chunk_size=500, chunk_overlap=50):
    """
    Splits documents into smaller chunks for embedding.
    Returns a list of chunks.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    all_chunks = []
    for doc in documents:
        chunks = text_splitter.split_text(doc)
        all_chunks.extend(chunks)

    return all_chunks


if __name__ == "__main__":
    from load_documents import load_documents
    docs = load_documents("../data/documents")
    chunks = chunk_documents(docs)
    print(f"Created {len(chunks)} chunks.")
    print("First chunk preview:", chunks[0][:200])  # Show first 200 characters
