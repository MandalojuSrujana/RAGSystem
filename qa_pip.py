# src/qa_pipeline_local.py

import os
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ------------------------------
# 1️⃣ Load FAISS vector store
# ------------------------------
def load_vector_store(save_path="../data/vector_store"):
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

def retrieve_similar_chunks(query, index, chunks, top_k=3):
    # Encode query
    query_vec = embedding_model.encode([query])
    distances, indices = index.search(query_vec, top_k)
    results = [chunks[i] for i in indices[0]]
    return results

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
    # 4a. Retrieve relevant chunks
    relevant_chunks = retrieve_similar_chunks(query, index, chunks, top_k)
    context = "\n\n".join(relevant_chunks)
    
    # 4b. Truncate context to avoid model confusion (CPU-friendly)
    if len(context) > 1500:
        context = context[-1500:]
    
    # 4c. Prepare clear prompt for the model
    prompt = f"""You are an expert assistant. Answer the user's question based ONLY on the context below.

    CONTEXT:
    {context}

    QUESTION:
    {query}

    Answer in clear, complete sentences, explaining the details where necessary.If the context contains lists, convert them into full sentences with explanations.Do not copy phrases word-for-word."""
    # 4d. Tokenize and generate answer
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, max_length=400)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # 4e. Clean output (remove prompt echoes)
    answer = answer.replace("Question:", "").replace("Answer:", "").strip()
    
    # 4f. Handle missing info safely
    if len(answer) == 0 or "I do not know" in answer.lower():
        answer = "Sorry, the document does not contain information related to this question."
    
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
