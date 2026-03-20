import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array
import numpy as np
import os
import cv2
import tkinter as tk
from tkinter import filedialog
from googletrans import Translator
from gtts import gTTS
import playsound
import tempfile
import threading
from PIL import Image, ImageTk

# Global variables
img_window = None
last_prediction_en = ""
selected_language_code = 'en'
current_img = None
confidence = 0.0

# Load the trained model
try:
    model = tf.keras.models.load_model('Breed_model.h5')
except OSError:
    print("Error: Model file 'Breed_model.h5' not found. Please train the model first.")
    exit()

# Get class labels from dataset
try:
    class_labels = sorted(os.listdir('F:/Projects/Moomentum/Cow_Buffalo_BreedDetection/dataset/train'))
except FileNotFoundError:
    print("Error: Dataset folder not found. Please check dataset path.")
    exit()

# Language options
INDIAN_LANGUAGES = {
    'English': 'en',
    'हिन्दी': 'hi',
    'मराठी': 'mr',
    'తెలుగు': 'te',
    'தமிழ்': 'ta',
    'ಕನ್ನಡ': 'kn'
}

# Breed translations (hardcoded for reliability)
BREED_TRANSLATIONS = {
    "Gir": {"en": "Gir", "hi": "गिर", "mr": "गिर", "te": "గిర్", "ta": "கிர்", "kn": "ಗಿರ್"},
    "Sahiwal": {"en": "Sahiwal", "hi": "साहीवाल", "mr": "साहीवाल", "te": "సాహివాల్", "ta": "சாஹிவால்", "kn": "ಸಾಹಿವಾಲ್"},
    "Ongole": {"en": "Ongole", "hi": "ओंगोल", "mr": "ओंगोल", "te": "ఒంగోలు", "ta": "ஒங்கோல்", "kn": "ಒಂಗೋಲೆ"}
    # ➕ Add more breeds here as needed
}

# Set language
def set_language(lang_name):
    global selected_language_code
    selected_language_code = INDIAN_LANGUAGES[lang_name]
    print(f"Language set to {lang_name}")
    update_ui_with_prediction()

# Play audio
def play_audio(text_to_speak, lang_code):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as fp:
            tts = gTTS(text=text_to_speak, lang=lang_code)
            tts.save(fp.name)
            audio_file_path = fp.name

        playsound.playsound(audio_file_path)
        os.remove(audio_file_path)
    except Exception as e:
        print(f"Audio playback failed: {e}")

# UI update
def update_ui_with_prediction():
    global last_prediction_en, confidence

    if last_prediction_en:
        try:
            if last_prediction_en in BREED_TRANSLATIONS:
                translated_breed = BREED_TRANSLATIONS[last_prediction_en].get(selected_language_code, last_prediction_en)
            else:
                translator = Translator()
                translated_breed = translator.translate(last_prediction_en, dest=selected_language_code).text

            display_text = f"{translated_breed} ({confidence * 100:.2f}%)"
            result_label.config(text=display_text)

            speech_text = f"{translated_breed}, {confidence * 100:.2f} percent"
            threading.Thread(target=play_audio, args=(speech_text, selected_language_code)).start()

        except Exception as e:
            print(f"Translation failed: {e}")
            result_label.config(text=last_prediction_en)
            threading.Thread(target=play_audio, args=(last_prediction_en, 'en')).start()
    else:
        result_label.config(text="Please upload or capture an image.")

# Prediction function (any image size allowed)
def predict_image(img_path):
    global last_prediction_en, current_img, confidence

    try:
        # Check path
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image file not found: {img_path}")

        # Use correct imports
        img_raw = load_img(img_path)  # no target size here, free size
        img_raw = img_raw.convert("RGB")
        # For prediction, resize internally to what model expects (e.g. 224×224)
        img_resized = img_raw.resize((224, 224))
        arr = img_to_array(img_resized)
        arr = np.expand_dims(arr, axis=0)
        arr = arr / 255.0

        predictions = model.predict(arr, verbose=0)
        if predictions.ndim != 2:
            raise ValueError(f"Unexpected predictions shape: {predictions.shape}")

        predicted_index = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_index])
        predicted_class_en = class_labels[predicted_index]

        last_prediction_en = predicted_class_en

        # Display image in GUI
        pil_img = img_raw.resize((250, 250))
        current_img = ImageTk.PhotoImage(pil_img)
        img_label.config(image=current_img)

        update_ui_with_prediction()

    except Exception as e:
        print("Prediction failed:", repr(e))
        result_label.config(text=f"Prediction Failed: {e}")
        last_prediction_en = ""

# Open file
def open_image():
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
    if file_path:
        predict_image(file_path)

# Camera
def capture_image():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    cv2.namedWindow("Press 'C' to Capture, 'ESC' to Exit")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture.")
            break

        cv2.imshow("Press 'C' to Capture, 'ESC' to Exit", frame)
        key = cv2.waitKey(1)

        if key == ord('c'):
            save_dir = "test_image"
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            img_path = os.path.join(save_dir, "captured_image.png")
            cv2.imwrite(img_path, frame)
            cap.release()
            cv2.destroyAllWindows()
            predict_image(img_path)
            break
        elif key == 27:
            cap.release()
            cv2.destroyAllWindows()
            break

# GUI setup
root = tk.Tk()
root.title("🐄 Pashu Mirta AI")
root.geometry("600x600")
root.configure(bg="#f0f0f0")

header_label = tk.Label(root, text="🐄 Pashu Mirta AI", font=("Arial", 20, "bold"), bg="#f0f0f0", fg="#333")
header_label.pack(pady=20)

main_frame = tk.Frame(root, bg="#f0f0f0")
main_frame.pack(pady=10)

open_button = tk.Button(main_frame, text="Open Image", command=open_image, font=("Arial", 12),
                        bg="#4CAF50", fg="white", padx=10, pady=5)
open_button.pack(side=tk.LEFT, padx=10)

capture_button = tk.Button(main_frame, text="Capture from Camera", command=capture_image, font=("Arial", 12),
                           bg="#2196F3", fg="white", padx=10, pady=5)
capture_button.pack(side=tk.LEFT, padx=10)

img_label = tk.Label(root, bg="#f0f0f0")
img_label.pack(pady=15)

result_label = tk.Label(root, text="Please upload or capture an image.", font=("Arial", 16),
                        bg="#f0f0f0", fg="#555", justify=tk.CENTER)
result_label.pack(pady=20)

lang_frame = tk.Frame(root, bg="#f0f0f0")
lang_frame.pack(pady=10)

lang_label = tk.Label(lang_frame, text="Select Language:", font=("Arial", 12), bg="#f0f0f0", fg="#333")
lang_label.pack(side=tk.LEFT, padx=5)

lang_options = list(INDIAN_LANGUAGES.keys())
lang_var = tk.StringVar(root)
lang_var.set('English')

lang_menu = tk.OptionMenu(lang_frame, lang_var, *lang_options, command=set_language)
lang_menu.config(font=("Arial", 10), bg="white")
lang_menu.pack(side=tk.LEFT, padx=5)

root.mainloop()