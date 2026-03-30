from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

documents = [
    "Cats are small domesticated animals.",
    "Dogs are loyal pets.",
    "Pizza is a popular Italian dish.",
    "Basketball is played with a ball and a hoop.",
    "Paris is the capital of France."
]

query = "food with cheese"

# Convert to embeddings
doc_embeddings = model.encode(documents)
query_embedding = model.encode([query])

# Build nearest neighbor index
nn = NearestNeighbors(n_neighbors=2, metric="cosine")
nn.fit(doc_embeddings)

# Find closest documents
distances, indices = nn.kneighbors(query_embedding)

print("Query:", query)
print()

for i, idx in enumerate(indices[0]):
    print(f"Result {i+1}: {documents[idx]}")
    print(f"Distance: {distances[0][i]:.3f}")
    print()