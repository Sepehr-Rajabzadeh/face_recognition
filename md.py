import cv2
import numpy as np
import pickle
from tkinter import Tk, simpledialog, messagebox
from deepface import DeepFace
from scipy.spatial.distance import cosine

# Initialize Tkinter
root = Tk()
root.withdraw()  # #

# Load known face embeddings and user info
try:
    with open('known_faces.pkl', 'rb') as f:
        known_faces = pickle.load(f)  
except FileNotFoundError:
    known_faces = {}

# Functions

def capture_new_user_images(cap, num_images=5):
    images = []
    for i in range(num_images):
        success, frame = cap.read()
        if success:
            images.append(frame)
    return images  # #

def get_embeddings(images):
    embeddings = []
    for img in images:
        result = DeepFace.represent(img_path=img, model_name="َArcFace", enforce_detection=False, detector_backend='opencv')
        embeddings.append(result[0]['embedding'])
    return embeddings  # #

def get_user_info():
    name = simpledialog.askstring("Input", "Enter your name:")
    age = simpledialog.askstring("Input", "Enter your age:")
    return name, age  # #

def save_user_images(name, images):
    for i, img in enumerate(images):
        cv2.imwrite(f"{name}_{i}.jpg", img)  # #

def add_new_user(cap):
    name, age = get_user_info()
    if not name or not age:
        return
    images = capture_new_user_images(cap)
    if not images:
        return
    save_user_images(name, images)
    embeddings = get_embeddings(images)
    mean_embedding = np.mean(embeddings, axis=0)
    known_faces[name] = {'age': age, 'embedding': mean_embedding}
    with open('known_faces.pkl', 'wb') as f:
        pickle.dump(known_faces, f)
    messagebox.showinfo("Success", f"User {name} added successfully!")  # #

def recognize_face(image):
    try:
        img_embedding = DeepFace.represent(img_path=image, model_name="VGG-Face", enforce_detection=False, detector_backend='opencv')[0]['embedding']
    except:
        return "Unknown", None  # #
    
    min_dist = float('inf')
    recognized_name = "Unknown"
    user_info = None
    for name, info in known_faces.items():
        dist = cosine(img_embedding, info['embedding'])
        if dist < 0.4:  # #
            if dist < min_dist:
                min_dist = dist
                recognized_name = name
                user_info = info
    return recognized_name, user_info  # #

# -----------------------------
# Main Loop
# -----------------------------

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open video capture.")
    exit()

while True:
    success, frame = cap.read()
    if not success:
        continue

    name, user_info = recognize_face(frame)

    if name != "Unknown":
        age = user_info['age']
        cv2.putText(frame, f"{name}, Age: {age}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    else:
        cv2.putText(frame, "Unknown user. Press 'a' to add new user.", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow('Face Recognition', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('a'):
        add_new_user(cap)
    elif key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
