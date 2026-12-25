import cv2
from pathlib import Path
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
IMAGE_PATH = BASE_DIR / "images" / "input.jpg"

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    print("YOLO OBJECT DETECTION")
    print("-" * 40)

    if not IMAGE_PATH.exists():
        print("Image not found:", IMAGE_PATH)
        print("Place a photograph at images/input.jpg")
        return

    # Load pretrained YOLO model
    model = YOLO("yolo11n.pt")

    print("Pretrained YOLO model loaded.")

    # Perform object detection
    results = model.predict(
        source=str(IMAGE_PATH),
        conf=0.25,
        verbose=False
    )

    result = results[0]

    # Generate annotated image
    annotated_image = result.plot()

    output_path = OUTPUT_DIR / "yolo_detection.png"

    cv2.imwrite(
        str(output_path),
        annotated_image
    )

    print("\nDetected Objects:")

    if result.boxes is None or len(result.boxes) == 0:
        print("No objects detected.")

    else:
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            object_name = model.names[class_id]

            print(
                f"{object_name}: "
                f"{confidence:.2f}"
            )

    print("\nDetection image saved:", output_path)


if __name__ == "__main__":
    main()