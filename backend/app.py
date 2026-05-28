from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model
import numpy as np
import cv2

app = Flask(__name__)
CORS(app)

# Load model
model = load_model("backend/model/emotion_model.h5")

emotion_labels = [
    'angry',
    'disgust',
    'fear',
    'happy',
    'neutral',
    'sad',
    'surprise'
]

@app.route('/')
def home():
    return "Emotion Detection Backend Running!"

@app.route('/predict', methods=['POST'])
def predict():

    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'})

    file = request.files['image']

    # Convert image
    file_bytes = np.frombuffer(file.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)

    if image is None:
        return jsonify({'error': 'Invalid image'})

    image = cv2.resize(image, (48, 48))
    image = image / 255.0

    image = np.expand_dims(image, axis=0)
    image = np.expand_dims(image, axis=-1)

    prediction = model.predict(image)

    emotion = emotion_labels[np.argmax(prediction)]

    return jsonify({
        'emotion': emotion
    })

if __name__ == '__main__':
    app.run(debug=True)