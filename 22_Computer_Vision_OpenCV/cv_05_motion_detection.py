import cv2
import numpy as np
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    print("REAL-TIME MOTION DETECTION")
    print("-" * 40)

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Could not access webcam.")
        return

    # Create background subtraction model
    background_subtractor = (
        cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=40,
            detectShadows=True
        )
    )

    kernel = np.ones((5, 5), np.uint8)

    print("Motion detection started.")
    print("Press Q to quit.")
    print("Press S to save a snapshot.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame.")
                break

            frame = cv2.resize(frame, (640, 480))

            # Generate foreground mask
            mask = background_subtractor.apply(frame)

            # Remove shadow pixels
            _, mask = cv2.threshold(
                mask, 200, 255, cv2.THRESH_BINARY
            )

            # Remove small noise
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                kernel
            )

            mask = cv2.dilate(
                mask, kernel, iterations=2
            )

            # Find moving regions
            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            motion_detected = False

            for contour in contours:
                area = cv2.contourArea(contour)

                if area < 1200:
                    continue

                x, y, w, h = cv2.boundingRect(contour)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                motion_detected = True

            status = (
                "Motion Detected"
                if motion_detected
                else "No Motion"
            )

            cv2.putText(
                frame,
                status,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

            cv2.imshow(
                "Motion Detection", frame
            )

            cv2.imshow(
                "Foreground Mask", mask
            )

            key = cv2.waitKey(30) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("s"):
                snapshot_path = (
                    OUTPUT_DIR / "motion_snapshot.png"
                )

                cv2.imwrite(
                    str(snapshot_path), frame
                )

                print(
                    "Snapshot saved:",
                    snapshot_path
                )

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("Motion detection stopped.")


if __name__ == "__main__":
    main()