from ultralytics import YOLO
import cv2
import tkinter as tk
from threading import Thread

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

# ================= DETECTION THREAD =================

def detect(model, class_names, text_var):
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        text_var.set("Camera not accessible")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, conf=0.5)

        detected_word = None

        if results and results[0].boxes is not None:
            for cls in results[0].boxes.cls.int().tolist():
                label = class_names[cls].lower().replace(" ", "")
                if label in translations:
                    detected_word = label
                    break

        if detected_word:
            lines = [f"Detected: {detected_word.upper()}"]
            for lang, txt in translations[detected_word].items():
                lines.append(f"{lang}: {txt}")

            text_var.set("\n".join(lines))

    cap.release()

# ================= MAIN GUI =================

def main():
    root = tk.Tk()
    root.title("ASL → Regional Language Output")
    root.geometry("450x320")

    text_var = tk.StringVar()
    text_var.set("Waiting for detection...")

    label = tk.Label(
        root,
        textvariable=text_var,
        font=("Segoe UI", 16),
        justify="left",
        wraplength=420
    )
    label.pack(padx=20, pady=20, anchor="w")

    # LOAD YOLO MODEL
    model = YOLO(r"best.pt")
    class_names = model.names

    # START DETECTION THREAD (NO cv2.imshow)
    Thread(
        target=detect,
        args=(model, class_names, text_var),
        daemon=True
    ).start()

    root.mainloop()

# ================= ENTRY POINT =================

if __name__ == "__main__":
    main()