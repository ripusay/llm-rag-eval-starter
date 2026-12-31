from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS = [
    "RAG menggabungkan pencarian dokumen dengan model bahasa untuk mengurangi halusinasi.",
    "Evaluasi retrieval mengukur apakah dokumen yang tepat muncul di urutan teratas.",
    "PyTorch dan Hugging Face sering dipakai untuk fine-tuning serta inferensi model.",
]

def retrieve(query: str, top_k: int = 2):
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(DOCS + [query])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
    return [(DOCS[i], float(score)) for i, score in ranked]

def evaluate(test_cases):
    hits = 0
    for query, expected_keyword in test_cases:
        results = retrieve(query, top_k=1)
        top_doc = results[0][0].lower()
        if expected_keyword.lower() in top_doc:
            hits += 1
    return hits / len(test_cases)

if __name__ == "__main__":
    tests = [
        ("apa itu RAG?", "halusinasi"),
        ("bagaimana cara cek retrieval?", "urutan"),
    ]
    acc = evaluate(tests)
    print(f"Hit@1 accuracy: {acc:.2f}")
    for doc, score in retrieve("fine-tuning model", top_k=2):
        print(f"[{score:.3f}] {doc}")
