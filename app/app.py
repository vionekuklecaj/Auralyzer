import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st

st.set_page_config(page_title="Auralyzer", page_icon="🎵")

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from models.emotion_model import create_model


music_recommendations = {
    "angry": ["Intro III - NF", "Duality - Slipknot", "Lose Yourself - Eminem"],
    "disgust": ["bad guy - Billie Eilish", "Toxic - Britney Spears", "Seven Nation Army - The White Stripes"],
    "fear": ["Fix You - Coldplay", "Lovely - Billie Eilish", "The Night We Met - Lord Huron"],
    "happy": ["Riptide - Vance Joy", "Levitating - Dua Lipa", "Sun is shining - Bob Marley"],
    "neutral": ["Sunflower - Post Malone", "Yellow - Coldplay", "Ocean Eyes - Billie Eilish"],
    "sad": ["Someone Like You - Adele", "Let Her Go - Passenger", "All I Want - Kodaline"],
    "surprise": ["Blinding Lights - The Weeknd", "Starboy - The Weeknd", "Wake Me Up - Avicii"]
}

class_names = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

emotion_colors = {
    "happy": "#FFD93D",
    "sad": "#5DADE2",
    "angry": "#E74C3C",
    "fear": "#7D3C98",
    "neutral": "#95A5A6",
    "surprise": "#F39C12",
    "disgust": "#27AE60"
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])


@st.cache_resource
def load_model():
    model = create_model(num_classes=len(class_names))

    model.load_state_dict(
        torch.load(
            "saved_models/emotion_model.pth",
            map_location=device,
            weights_only=True
        )
    )

    model = model.to(device)
    model.eval()

    return model


@st.cache_resource
def load_face_detector():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(cascade_path)


def crop_face(image):
    image_np = np.array(image)

    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

    face_detector = load_face_detector()

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    if len(faces) == 0:
        return image, None

    faces = sorted(faces, key=lambda face: face[2] * face[3], reverse=True)

    x, y, w, h = faces[0]

    padding = 10

    x1 = max(x - padding, 0)
    y1 = max(y - padding, 0)
    x2 = min(x + w + padding, image_np.shape[1])
    y2 = min(y + h + padding, image_np.shape[0])

    cropped = image_np[y1:y2, x1:x2]

    cropped_image = Image.fromarray(cropped)

    return cropped_image, (x1, y1, x2, y2)


def predict_emotion(image):

    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        top_probs, top_indices = torch.topk(probabilities, 3)

    emotion = class_names[top_indices[0][0].item()]
    confidence = top_probs[0][0].item() * 100

    top_3_emotions = []

    for i in range(3):
        emotion_name = class_names[top_indices[0][i].item()]
        emotion_confidence = top_probs[0][i].item() * 100

        top_3_emotions.append(
            (emotion_name, emotion_confidence)
        )

    return emotion, confidence, top_3_emotions


model = load_model()

st.title("Auralyzer")
st.subheader("AI Emotion Detection + Music Recommendation")

st.caption("Tip: Use good lighting and keep your face centered for better results.")

input_method = st.radio(
    "Select how you want to provide an image:",
    ["Upload Image", "Take Picture"]
)

image = None

if input_method == "Upload Image":
    uploaded_file = st.file_uploader(
        "Upload a face image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

else:
    camera_file = st.camera_input("Take a picture")

    if camera_file is not None:
        image = Image.open(camera_file).convert("RGB")


if image is not None:
    st.image(image, caption="Original Image", use_container_width=True)

    cropped_image, face_box = crop_face(image)

    if face_box is None:
        st.warning("No face detected clearly. Using the full image instead.")
    else:
        st.image(cropped_image, caption="Detected Face Crop", use_container_width=True)

    emotion, confidence, top_3_emotions = predict_emotion(cropped_image)

    bg_color = emotion_colors.get(emotion, "#FFFFFF")

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg_color};
            transition: background-color 0.5s ease;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

    st.success(f"Detected Emotion: {emotion.upper()}")
    st.info(f"Confidence: {confidence:.2f}%")

    st.subheader("Top 3 Emotion Probabilities")

    for emotion_name, emotion_confidence in top_3_emotions:

        st.write(f"{emotion_name.upper()}: {emotion_confidence:.2f}%")

        st.progress(min(int(emotion_confidence), 100))

    if confidence < 50:
        st.warning(
            "Low confidence prediction. Try better lighting or a clearer face image."
        )

    st.subheader("Recommended Songs")

    for song in music_recommendations[emotion]:
        st.write(f"• {song}")