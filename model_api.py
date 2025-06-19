from flask import Flask, request, jsonify
import tensorflow as tf
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import gdown

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "8095_balanced.keras")

if not os.path.exists(MODEL_PATH):
    # public Google Drive dosya linki: https://drive.google.com/file/d/FILE_ID/view?usp=sharing
    url = "https://drive.google.com/file/d/1M10ZBp3W3oPQYUNOuNA1PX0hq5cJcY6r/view?usp=drive_link"
    gdown.download(url, MODEL_PATH, quiet=False)

multiclass_model = tf.keras.models.load_model(MODEL_PATH)

severity_mapping = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR"
}

@app.route("/predict", methods=["POST"])
def predict_class():
    if "images" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    
    file = request.files["images"]

    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    RGBImg = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    RGBImg= cv2.resize(RGBImg,(224,224))

    plt.imshow(RGBImg)
    image = np.array(RGBImg) / 255.0
    
    predict = multiclass_model.predict(np.array([image]))
    predicted_class = np.argmax(predict, axis=1)[0]
    confidence = float(np.max(predict)) * 100

    severity = severity_mapping.get(predicted_class, "Unknown")

    if severity == "No DR":
        result = "No DR"
        result_confidence = float(predict[0][0]) * 100
        severity_text = f"The patient has {severity} with {result_confidence:.2f}% probability."
    else:
        result = "DR"
        result_confidence = float(np.sum(predict[0][1:])) * 100  # No DR hariç tüm sınıfların toplamı

        if "DR" in severity:
            severity_text = f"The patient has {severity} with {confidence:.2f}% probability."
        else:
            severity_text = f"The patient has {severity} DR with {confidence:.2f}% probability."

    return jsonify({
    "result": result,
    "result_confidence": f"{result_confidence:.2f}%",
    "severity": severity_text,
    "probabilities": predict[0].tolist()
    })
        

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)