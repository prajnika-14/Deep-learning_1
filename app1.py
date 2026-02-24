import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np

# Model definition (must match training)
class PneumoniaNet(nn.Module):
    def __init__(self):
        super(PneumoniaNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = nn.functional.relu(x)
        x = self.conv2(x)
        x = nn.functional.relu(x)
        x = nn.functional.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = nn.functional.relu(x)
        x = self.fc2(x)
        return x

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PneumoniaNet().to(device)
model.load_state_dict(torch.load("mnist_model.pth", map_location=device))
model.eval()

# Streamlit UI
st.title("🩺 Doctor-in-the-Loop MNIST Classifier")
st.write("Upload a handwritten digit (0–9), and let’s see what the AI predicts. 🧠")

uploaded_file = st.file_uploader("Upload an image (digit)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('L')
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    image_tensor = transform(image).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        output = model(image_tensor)
        _, predicted = torch.max(output.data, 1)
        confidence = torch.nn.functional.softmax(output, dim=1)[0][predicted].item() * 100

    st.write(f"### 🧠 AI Prediction: **{predicted.item()}** ({confidence:.2f}% confidence)")

    # Doctor in the loop concept
    st.info("👩‍⚕️ Doctor’s review: AI’s prediction is a suggestion, not a diagnosis. Final verification should be done by a human expert.")
