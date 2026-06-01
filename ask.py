from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import ollama
import pickle

print("Loading Embedding Model...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

print("Loading FAISS Index...")
index = faiss.read_index("vector.index")

print("Loading Chunks...")
with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

print("Ready to Answer Questions!")

# ==========================
# ASK QUESTIONS
# ==========================

while True:
    try:
        question = input("\nAsk a Question (type 'exit' to quit): ")
    except EOFError:
        break

    if question.lower() == "exit":
        break

    # Convert Question to Embedding
    query_embedding = embedding_model.encode([question])

    # Search Similar Chunks
    distances, indices = index.search(
        np.array(query_embedding).astype("float32"),
        k=2
    )

    # Build Context
    context = ""
    for idx in indices[0]:
        if idx != -1:  # faiss returns -1 if there aren't enough results
            context += chunks[idx] + "\n"

    print("\nRetrieved Context:")
    print("=" * 50)
    print(context)
    print("=" * 50)

    # Prompt
    prompt = f"""
Answer ONLY using the context below.

Context:
{context}

Question:
{question}
"""

    # LLM Call
    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    print("\nAnswer:")
    print(response["message"]["content"])
