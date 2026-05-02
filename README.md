# Railway Track Fault Detection via Edge Sensors 🚂⚡

This project is a 4-hour Edge AI build challenge aimed at detecting faults (cracks, breaks) in railway tracks using **On-Device Edge Computing**. The system uses a highly optimized, lightweight Convolutional Neural Network (MobileNetV2) running purely on CPU without any cloud dependencies.

## 🏆 Project Constraints Met
- **On-Device Inference ONLY**: No cloud APIs are used. Inference runs locally on the CPU (simulating an Edge device like a Raspberry Pi).
- **Lightweight Model**: The model is converted to TensorFlow Lite (`.tflite`) format, bringing the size down to just **2.6 MB** (well below the <50 MB constraint).
- **Ultra-Low Latency**: Inference executes in ~15-20 milliseconds (well below the <100 ms limit).
- **Power Efficient**: By leveraging MobileNetV2 architecture and TFLite quantization, it guarantees low power consumption and high speed.

---

## 💻 Tech Stack
- **Deep Learning**: TensorFlow / Keras (MobileNetV2)
- **Edge Inference**: TensorFlow Lite (`tf.lite.Interpreter`)
- **Computer Vision**: OpenCV, Pillow
- **Frontend Dashboard**: Flask, HTML5, CSS3 (Glassmorphism UI)
- **Data Manipulation**: NumPy, Scikit-learn

---

## 📂 Project Structure
```text
Railway/
│
├── data/                   # Organized dataset (fault/ and normal/ images) (Ignored in Git)
├── model/                  # Contains the raw .h5 model
├── tflite_model/           # Contains the optimized model.tflite (2.6 MB)
├── templates/              # Contains the HTML UI for the Flask dashboard
│
├── train.py                # Script to load data, build, train, and export the TFLite model
├── infer.py                # Command-line script to test Edge inference latency
├── app.py                  # Flask backend to serve the visual Edge AI Dashboard
├── generate_report.py      # Python script to generate the .docx report
├── requirements.txt        # Required Python libraries
└── test.jpg                # A sample image for testing the CLI inference
```

---

## 🚀 How to Run the Project

### 1. Setup the Environment
First, create a virtual environment and install the required dependencies:
```bash
python -m venv edge_env
# Windows
edge_env\Scripts\activate
# Mac/Linux
source edge_env/bin/activate

pip install -r requirements.txt
```

### 2. Run the Edge AI Visual Dashboard (Demo)
To visually demonstrate the real-time inference on a local network, run the web dashboard:
```bash
python app.py
```
Open your browser and navigate to `http://localhost:5000`. You can drag-and-drop any railway track image to instantly see the prediction, confidence score, and exact latency in milliseconds.

### 3. Run Command-Line Inference
To purely test the edge inference engine and latency in the terminal:
```bash
python infer.py
```
This will process `test.jpg` and output whether a fault was detected, alongside the confidence metric and latency.

---

## 📊 Evaluation Metrics
- **Training Accuracy**: ~96%
- **Validation Accuracy**: ~78%
- **Average Edge Latency**: ~17 ms (Tested on standard CPU)

*Built as a proof-of-concept for real-time edge monitoring of railway infrastructure.*
