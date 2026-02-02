# src/qa_pipeline_local.py

import os
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def is_valid_question(query):
    if len(query.strip()) < 5:
        return False
    if query.strip().lower() in ["what", "why", "how", "?", "??"]:
        return False
    return True

# ------------------------------
# 1️⃣ Load FAISS vector store
# ------------------------------
def load_vector_store():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    save_path = os.path.join(base_dir, "data", "vector_store")

    index_path = os.path.join(save_path, "faiss_index.index")
    chunks_path = os.path.join(save_path, "chunks.pkl")

    index = faiss.read_index(index_path)
    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)

    return index, chunks


# ------------------------------
# 2️⃣ Embedding model for retrieval
# ------------------------------
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

def retrieve_similar_chunks(query, index, chunks, top_k=3, threshold=1.2):
    query_vec = embedding_model.encode([query])
    distances, indices = index.search(query_vec, top_k)

    relevant_chunks = []
    for dist, idx in zip(distances[0], indices[0]):
        if dist < threshold:  # lower distance = more relevant
            relevant_chunks.append(chunks[idx])

    return relevant_chunks

# ------------------------------
# 3️⃣ Load FLAN-T5-BASE model
# ------------------------------
model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# ------------------------------
# 4️⃣ QA function
# ------------------------------
def answer_query_local(query, index, chunks, top_k=3):

    # 1️⃣ Validate question
    if not is_valid_question(query):
        return "INVALID_QUESTION"

    # 2️⃣ Retrieve relevant chunks
    relevant_chunks = retrieve_similar_chunks(query, index, chunks, top_k)

    if len(relevant_chunks) == 0:
        return "CONTACT_SUPPORT"

    # 3️⃣ Build context
    context = "\n\n".join(relevant_chunks)
    context = context[-1500:]  # safe truncation

    # 4️⃣ Prompt
    prompt = f"""
You are a hospital information assistant.
Answer the question ONLY using the context below.

Context:
{context}

Question:
{query}

Answer in clear, complete sentences.
"""

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, max_length=400)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    # 5️⃣ Final answer validation
    if len(answer) < 10:
        return "CONTACT_SUPPORT"

    return answer

# ------------------------------
# 5️⃣ Main loop
# ------------------------------
if __name__ == "__main__":
    print("Loading vector store and chunks...")
    index, chunks = load_vector_store()
    print(f"Loaded {len(chunks)} chunks.\n")

    while True:
        query = input("Enter your question (or 'exit' to quit): ")
        if query.lower() == "exit":
            break

        answer = answer_query_local(query, index, chunks)
        print("\nAnswer:", answer, "\n")
