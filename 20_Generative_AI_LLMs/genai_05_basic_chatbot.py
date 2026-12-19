from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


knowledge_base = [
    {
        "question": "What is artificial intelligence?",
        "answer": "Artificial Intelligence enables machines to perform tasks that normally require human intelligence."
    },
    {
        "question": "What is machine learning?",
        "answer": "Machine Learning is a branch of AI that allows computers to learn patterns from data."
    },
    {
        "question": "What is deep learning?",
        "answer": "Deep Learning uses multi-layered neural networks to learn complex patterns."
    },
    {
        "question": "What is a neural network?",
        "answer": "A neural network is a computing model inspired by the structure of the human brain."
    },
    {
        "question": "What is a transformer?",
        "answer": "A Transformer is a neural network architecture that uses attention mechanisms to process sequences."
    },
    {
        "question": "What is generative AI?",
        "answer": "Generative AI creates new content such as text, images, audio, and code."
    }
]


def get_response(user_input, vectorizer, question_vectors):
    user_vector = vectorizer.transform([user_input])

    similarities = cosine_similarity(
        user_vector,
        question_vectors
    )[0]

    best_match = similarities.argmax()

    if similarities[best_match] < 0.15:
        return "Sorry, I don't know the answer to that question."

    return knowledge_base[best_match]["answer"]


def main():
    questions = [
        item["question"] for item in knowledge_base
    ]

    vectorizer = TfidfVectorizer()
    question_vectors = vectorizer.fit_transform(questions)

    print("BASIC AI CHATBOT")
    print("-" * 40)
    print("Ask me about AI, ML, Deep Learning, or Transformers.")
    print("Type 'exit' to stop.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print("Bot: Goodbye!")
            break

        if not user_input:
            print("Bot: Please enter a question.")
            continue

        response = get_response(
            user_input,
            vectorizer,
            question_vectors
        )

        print("Bot:", response)


if __name__ == "__main__":
    main()


    