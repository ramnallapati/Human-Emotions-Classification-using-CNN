from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import os
from werkzeug.utils import secure_filename

from utils import load_and_prep_image

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model
model = tf.keras.models.load_model("Model/Human_emtion_detection_model.keras")

class_names = [
    "anger",
    "disgust",
    "fear",
    "happy",
    "pain",
    "sad"
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return render_template(
            "index.html",
            prediction="No Image Uploaded!"
        )

    file = request.files["image"]

    if file.filename == "":
        return render_template(
            "index.html",
            prediction="No Image Selected!"
        )

    filename = secure_filename(file.filename)

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(filepath)

    image = load_and_prep_image(filepath)

    prediction = model.predict(image, verbose=0)

    predicted_class = class_names[np.argmax(prediction)]

    confidence = np.max(prediction) * 100

    return render_template(
        "index.html",
        prediction=predicted_class,
        confidence=f"{confidence:.2f}",
        image_path=filepath
    )


if __name__ == "__main__":
    app.run(debug=True)