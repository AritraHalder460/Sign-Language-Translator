from ultralytics import YOLO
import cv2

result_chair_from_detect_chair = None


def detect_chair(model, class_names):
    global result_chair_from_detect_chair
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame)
        annotated_frame = results[0].plot()
        cv2.imshow("Detection", annotated_frame)

        detected_classes = results[0].boxes.cls.int().tolist()
        detected_labels = [class_names[i] for i in detected_classes]

        if 'chair' in detected_labels:
            chair_detected = True
            result_chair_from_detect_chair = True
        else:
            chair_detected = False
            result_chair_from_detect_chair = False

        print(f"Chair detected: {chair_detected}")


        if cv2.waitKey(1) & 0xFF == ord(" "):
            break

    cap.release()
    cv2.destroyAllWindows()





if __name__ == "__main__":
    model = YOLO('best.pt')
    class_names = model.names
    while True:
        detect_chair(model, class_names)
