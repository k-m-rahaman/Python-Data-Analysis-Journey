from transformers import pipeline


def main():
    print("PRETRAINED TEXT GENERATION")
    print("-" * 45)

    generator = pipeline(
        "text-generation",
        model="distilgpt2",
        device=-1
    )

    prompt = "Artificial intelligence is transforming the world because"

    results = generator(
        prompt,
        max_new_tokens=60,
        num_return_sequences=1,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        pad_token_id=generator.tokenizer.eos_token_id
    )

    print("Prompt:")
    print(prompt)

    print("\nGenerated Text:")
    print(results[0]["generated_text"])


if __name__ == "__main__":
    main()