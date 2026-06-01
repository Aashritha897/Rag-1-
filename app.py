from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import ollama
import pickle

# ==========================
# STEP 1: READ PDF
# ==========================

print("Reading PDF...")

reader = PdfReader("notes.pdf")

text = ""

for page in reader.pages:
    page_text = page.extract_text()

    if page_text:
        text += page_text

print("PDF Loaded!")

# ==========================
# STEP 2: CHUNKING
# ==========================

print("Creating Chunks...")

chunk_size = 300

chunks = []

for i in range(0, len(text), chunk_size):
    chunk = text[i:i + chunk_size]
    chunks.append(chunk)

print(f"Total Chunks: {len(chunks)}")

# ==========================
# STEP 3: EMBEDDINGS
# ==========================

print("Loading Embedding Model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Creating Embeddings...")

embeddings = embedding_model.encode(chunks)

print("Embeddings Created!")

# ==========================
# STEP 4: VECTOR DATABASE
# ==========================

print("Building FAISS Index...")

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(
    np.array(embeddings).astype("float32")
)

print("Vector DB Ready!")

# ==========================
# STEP 5: SAVE TO DISK
# ==========================

print("Saving FAISS Index and Chunks...")

faiss.write_index(index, "vector.index")

with open("chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("Ingestion Complete! You can now run ask.py to query.")