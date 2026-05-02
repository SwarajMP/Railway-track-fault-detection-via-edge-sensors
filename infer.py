import tensorflow as tf
import numpy as np
import cv2
import time

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path="tflite_model/model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Load image
img_path = "test.jpg"  # change this
img = cv2.imread(img_path)
img = cv2.resize(img, (128,128))
img = img / 255.0
img = np.expand_dims(img, axis=0).astype(np.float32)

# Measure latency
start = time.time()

interpreter.set_tensor(input_details[0]['index'], img)
interpreter.invoke()

end = time.time()

output = interpreter.get_tensor(output_details[0]['index'])[0][0]

# Prediction
if output < 0.5:
    print("❌ Fault Detected")
else:
    print("✅ Normal Track")

print(f"Confidence: {output:.4f}")
print(f"Latency: {(end-start)*1000:.2f} ms")
