from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

import numpy as np
from langchain_google_genai import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

sentences = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is a subset of artificial intelligence.",
    "Python is a popular programming language for data science.",
]

vectors = embeddings.embed_documents(sentences)

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print("=== Vectors ===")
for i, (sentence, vector) in enumerate(zip(sentences, vectors)):
    print(f"[{i+1}] '{sentence[:50]}...'")
    print(f"     dim={len(vector)}, first5={[round(v, 4) for v in vector[:5]]}")

print("\n=== Cosine Similarity ===")
for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        score = cosine_similarity(vectors[i], vectors[j])
        label = "<-- most similar" if score == max(
            cosine_similarity(vectors[a], vectors[b])
            for a in range(len(sentences))
            for b in range(a + 1, len(sentences))
        ) else ""
        print(f"[{i+1}] vs [{j+1}]: {score:.4f}  {label}")
        print(f"  '{sentences[i][:45]}...'")
        print(f"  '{sentences[j][:45]}...'")
