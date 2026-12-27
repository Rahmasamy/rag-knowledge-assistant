
from app.embeddings.encoder import EmbeddingEncoder
from app.embeddings.similarity import cosine_similarity


sentences = [
    "Python is a popular programming language.",
    "Python is widely used for software development.",
    "PostgreSQL is a relational database.",
    "SQL databases support structured queries."
]

encoder = EmbeddingEncoder()

embeddings = encoder.encode(sentences)

print("Embedding shape:", embeddings.shape)

for i in range(len(sentences)):

    for j in range(i + 1, len(sentences)):

        similarity = cosine_similarity(
            embeddings[i],
            embeddings[j]
        )

        print("\nSentence A:", sentences[i])
        print("Sentence B:", sentences[j])
        print("Similarity:", round(similarity, 4))
