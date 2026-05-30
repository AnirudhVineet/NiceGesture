from ultralytics import YOLO
import cv2

model = YOLO("runs/classify/train3/weights/best.pt")

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
cap.set(3, 320)
cap.set(4, 240)

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    small_frame = cv2.resize(frame, (224, 224))
    result = model.predict(small_frame, imgsz=224, verbose=False, device="cpu")[0]

    gesture = result.names[result.probs.top1]
    conf = result.probs.top1conf

    cv2.putText(frame, f"{gesture} ({conf:.2f})", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()