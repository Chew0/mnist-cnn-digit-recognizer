from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ConvNet().to(device)

try:
    model.load_state_dict(torch.load('mnist_cnn.pth', map_location=device))
    model.eval()
    print("-> Successfully loaded CNN model weights (mnist_cnn.pth)")
except FileNotFoundError:
    print("Error: 'mnist_cnn.pth' not found. Please run 'python mnist.py' first!")

try:
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("-> Successfully loaded data scaler (scaler.pkl)")
except FileNotFoundError:
    print("Error: 'scaler.pkl' not found!")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json['image']
        img_scaled = scaler.transform([data])
        img_tensor = torch.tensor(img_scaled, dtype=torch.float32).reshape(1, 1, 28, 28).to(device)
        
        with torch.no_grad():
            outputs = model(img_tensor)
            prediction = torch.argmax(outputs, dim=1).item()
            
        return jsonify({'prediction': prediction})
    except Exception as e:
        print(f"Internal error occurred during prediction: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(port=9000, debug=True)