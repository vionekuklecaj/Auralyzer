# Auralyzer

Auralyzer is an emotion recognition and music recommendation web application built with PyTorch and Streamlit.

The app detects emotions from facial images using deep learning and recommends songs based on the detected mood. Users can either upload an image or take a picture in real time using their webcam.

## Features

- Facial emotion recognition
- Real-time webcam support
- Image upload support
- Music recommendations based on emotion
- Dynamic UI background colors
- Face detection and cropping with OpenCV
- GPU training with CUDA
- Streamlit web application

## Emotions Detected

- Angry
- Disgust
- Fear
- Happy
- Neutral
- Sad
- Surprise

## Model

The project uses transfer learning with ResNet34 trained on the FER2013 facial emotion dataset.

Final accuracy achieved: **69.66%**

## Technologies Used

- Python
- PyTorch
- Torchvision
- Streamlit
- OpenCV
- NumPy
- Scikit-learn
- PIL

## Project Structure

```text
auralyzer/
├── app/
├── dataset/
├── models/
├── saved_models/
├── utils/
├── train.py
├── evaluate.py
├── predict.py
└── requirements.txt

```

## Run Locally
- Install dependencies: pip install -r requirements.txt
- Run the Streamlit app: streamlit run app/app.py

## Author

Developed by Vione Kuklecaj
