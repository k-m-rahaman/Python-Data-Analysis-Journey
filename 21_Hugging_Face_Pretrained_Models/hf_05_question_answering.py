from transformers import pipeline


def main():
    print("PRETRAINED QUESTION ANSWERING")
    print("-" * 45)

    qa_model = pipeline(
        "question-answering",
        model="deepset/minilm-uncased-squad2",
        device=-1
    )

    context = """
    Brainware University offers undergraduate and postgraduate programs.
    Students study computer science, artificial intelligence, machine learning,
    and other subjects. Practical projects and laboratory sessions help
    students develop technical skills. Students can also participate in
    workshops, clubs and technical events.
    """

    questions = [
        "Which subjects do students study?",
        "What helps students develop technical skills?",
        "What activities can students participate in?"
    ]

    for question in questions:
        result = qa_model(
            question=question,
            context=context
        )

        print("\nQuestion:", question)
        print("Answer:", result["answer"])
        print("Confidence:", round(result["score"], 4))


if __name__ == "__main__":
    main()