import cv2
from pathlib import Path
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    print("REAL-TIME YOLO OBJECT DETECTION")
    print("-" * 45)

    # Load pretrained model
    model = YOLO("yolo11n.pt")

    # Open webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Could not access webcam.")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Webcam started.")
    print("Press Q to quit.")
    print("Press S to save a snapshot.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame.")
                break

            # Run YOLO detection
            results = model.predict(
                source=frame,
                conf=0.35,
                imgsz=640,
                verbose=False
            )

            # Draw detection results
            annotated_frame = results[0].plot()

            cv2.imshow(
                "Real-Time YOLO Detection",
                annotated_frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("s"):
                output_path = (
                    OUTPUT_DIR / "live_detection.png"
                )

                cv2.imwrite(
                    str(output_path),
                    annotated_frame
                )

                print("Snapshot saved:", output_path)

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("Object detection stopped.")


if __name__ == "__main__":
    main()