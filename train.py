import cv2
import os

gesture_name = "Test"
save_path = f"Gestures/{gesture_name}"

os.makedirs(save_path, exist_ok=True)

cap = cv2.VideoCapture(0)
counter = 0

while True:
    ret, frame = cap.read()
    cv2.imshow("Capture", frame)

    key = cv2.waitKey(1)
    if key == ord("c"):
        cv2.imwrite(f"{save_path}/{counter}.jpg", frame)
        print("Captured", counter)
        counter += 1
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()