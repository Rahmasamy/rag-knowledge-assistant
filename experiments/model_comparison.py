
from app.embeddings.encoder import EmbeddingEncoder
from app.embeddings.similarity import cosine_similarity


models = [
    "all-MiniLM-L6-v2",
    "paraphrase-multilingual-MiniLM-L12-v2"
]

sentences = [
    "Python is a programming language.",
    "Python is used for software development.",
    "PostgreSQL is a relational database.",
    "Databases use SQL to retrieve structured data.",
    "The weather is sunny today."
]


for model_name in models:

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    encoder = EmbeddingEncoder(model_name)

    embeddings = encoder.encode(sentences)

    print("Embedding Shape:", embeddings.shape)
    print("Dimensions:", encoder.dimension)
    print("Max Sequence Length:", encoder.max_sequence_length)

    for i in range(len(sentences)):

        for j in range(i + 1, len(sentences)):

            similarity = cosine_similarity(
                embeddings[i],
                embeddings[j]
            )

            print(
                f"\nSimilarity: {similarity:.4f}"
            )

            print("A:", sentences[i])
            print("B:", sentences[j])
