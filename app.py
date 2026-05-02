import os
import time
import numpy as np
import cv2
import tensorflow as tf
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load TFLite model globally to simulate edge deployment
interpreter = tf.lite.Interpreter(model_path="tflite_model/model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    # Read the image file into OpenCV format
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    if img is None:
        return jsonify({'error': 'Invalid image format'})
        
    # Preprocess exactly as in infer.py
    img_resized = cv2.resize(img, (128, 128))
    img_normalized = img_resized / 255.0
    img_input = np.expand_dims(img_normalized, axis=0).astype(np.float32)
    
    # Measure latency
    start = time.time()
    
    interpreter.set_tensor(input_details[0]['index'], img_input)
    interpreter.invoke()
    
    end = time.time()
    latency = (end - start) * 1000
    
    # Get output
    output = interpreter.get_tensor(output_details[0]['index'])[0][0]
    
    # Prediction logic (fault=0, normal=1 based on training)
    if output < 0.5:
        result = "Fault Detected"
        status = "fault"
    else:
        result = "Normal Track"
        status = "normal"
        
    return jsonify({
        'prediction': result,
        'status': status,
        'confidence': f"{output:.4f}",
        'latency': f"{latency:.2f}"
    })

if __name__ == '__main__':
    # Run server on port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
