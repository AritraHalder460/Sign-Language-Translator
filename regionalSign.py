from ultralytics import YOLO
import cv2
import tkinter as tk
from threading import Thread
import time

# ================= TRANSLATIONS =================

translations = {
    "hello": {
        "Hindi": "नमस्ते",
        "Bengali": "নমস্কার",
        "Urdu": "سلام",
        "Tamil": "வணக்கம்"
    },
    "yes": {
        "Hindi": "हाँ",
        "Bengali": "হ্যাঁ",
        "Urdu": "ہاں",
        "Tamil": "ஆம்"
    },
    "no": {
        "Hindi": "नहीं",
        "Bengali": "না",
        "Urdu": "نہیں",
        "Tamil": "இல்லை"
    },
    "please": {
        "Hindi": "कृपया",
        "Bengali": "অনুগ্রহ করে",
        "Urdu": "براہ کرم",
        "Tamil": "தயவுசெய்து"
    },
    "thanks": {
        "Hindi": "धन्यवाद",
        "Bengali": "ধন্যবাদ",
        "Urdu": "شکریہ",
        "Tamil": "நன்றி"
    },
    "iloveyou": {
        "Hindi": "मैं तुमसे प्यार करता हूँ",
        "Bengali": "আমি তোমাকে ভালোবাসি",
        "Urdu": "میں تم سے محبت کرتا ہوں",
        "Tamil": "நான் உன்னை காதலிக்கிறேன்"
    }
}

# ================= GLOBALS =================

latest_frame = None
running = True

# ================= DETECTION THREAD =================

def detect(model, class_names, text_var):
    global latest_frame, running

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        text_var.set("Camera not accessible")
        return

    last_word = None

    while running:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=0.5, verbose=False)[0]

        if results.boxes is not None:
            for box in results.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                label = class_names[cls_id].lower().replace(" ", "")

                if label in translations:
                    # Bounding box
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

                    text = f"{label.capitalize()} {conf:.2f}"
                    cv2.putText(
                        frame, text,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (255, 0, 0),
                        2
                    )

                    # Update translation window only if changed
                    if label != last_word:
                        lines = [f"Detected: {label.upper()}"]
                        for lang, txt in translations[label].items():
                            lines.append(f"{lang}: {txt}")
                        text_var.set("\n".join(lines))
                        last_word = label

                    break  # show only top detection

        latest_frame = frame
        time.sleep(0.03)

    cap.release()

# ================= CAMERA DISPLAY (MAIN THREAD) =================

def show_camera():
    global latest_frame, running

    if not running:
        cv2.destroyAllWindows()
        return

    if latest_frame is not None:
        cv2.imshow("Detection", latest_frame)
        if cv2.waitKey(1) & 0xFF == 27:
            running = False

    root.after(10, show_camera)

# ================= MAIN GUI =================

root = tk.Tk()
root.title("Regional Language Output")
root.geometry("420x260")

text_var = tk.StringVar()
text_var.set("Waiting for detection...")

label = tk.Label(
    root,
    textvariable=text_var,
    font=("Segoe UI", 15),
    justify="left",
    wraplength=400
)
label.pack(padx=15, pady=15, anchor="w")

model = YOLO("best.pt")
class_names = model.names

Thread(
    target=detect,
    args=(model, class_names, text_var),
    daemon=True
).start()

def on_close():
    global running
    running = False
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_close)
root.after(10, show_camera)
root.mainloop()
