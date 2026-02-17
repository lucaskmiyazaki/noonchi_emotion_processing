from flask import Flask, request, jsonify
from flask_cors import CORS 
from fer.fer import FER
import cv2
import numpy as np

app = Flask(__name__)
CORS(app)
detector = FER(mtcnn=True)  # set mtcnn=False if you want faster CPU

@app.route("/emotion", methods=["POST"])
def emotion():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    data = file.read()
    npimg = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    faces = detector.detect_emotions(img)
    if not faces:
        return jsonify({"emotion": "none", "confidence": 0, "box": None})

    # Keep only the largest face
    face = max(faces, key=lambda f: f["box"][2] * f["box"][3])
    emotions = face["emotions"]
    emotion, confidence = max(emotions.items(), key=lambda x: x[1])

    return jsonify({
        "emotion": emotion,
        "confidence": confidence,
        "box": face["box"]
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
