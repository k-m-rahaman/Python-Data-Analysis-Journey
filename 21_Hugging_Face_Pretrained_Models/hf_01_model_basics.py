import torch
from transformers import AutoTokenizer, AutoModel


def main():
    print("HUGGING FACE MODEL BASICS")
    print("-" * 45)

    model_name = "distilbert-base-uncased"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    text = "Hugging Face makes pretrained AI models easy to use."

    inputs = tokenizer(text, return_tensors="pt")

    tokens = tokenizer.convert_ids_to_tokens(
        inputs["input_ids"][0]
    )

    print("Original Text:", text)
    print("\nTokens:", tokens)
    print("\nToken IDs:", inputs["input_ids"].tolist())

    model.eval()

    with torch.inference_mode():
        outputs = model(**inputs)

    print("\nModel Name:", model_name)
    print("Embedding Shape:", outputs.last_hidden_state.shape)
    print("Hidden Size:", model.config.hidden_size)


if __name__ == "__main__":
    main()