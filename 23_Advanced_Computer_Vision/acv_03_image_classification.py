from transformers import pipeline
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
IMAGE_PATH = BASE_DIR / "images" / "input.jpg"


def main():
    print("PRETRAINED IMAGE CLASSIFICATION")
    print("-" * 45)

    if not IMAGE_PATH.exists():
        print("Image not found:", IMAGE_PATH)
        print("Place a photograph at images/input.jpg")
        return

    # Load pretrained image classification model
    classifier = pipeline(
        "image-classification",
        model="microsoft/resnet-50",
        device=-1
    )

    print("Model loaded successfully.")

    # Perform image classification
    predictions = classifier(
        str(IMAGE_PATH),
        top_k=5
    )

    print("\nClassification Results:")

    for prediction in predictions:
        label = prediction["label"]
        score = prediction["score"]

        print(
            f"{label}: {score:.4f}"
        )


if __name__ == "__main__":
    main()