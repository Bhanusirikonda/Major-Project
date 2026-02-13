import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

from flask import Flask, request, jsonify
from flask_cors import CORS

# 🔹 Import your RAG function
from rag import ask

app = Flask(__name__)
CORS(app)

class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        ca = self.sigmoid(
            self.mlp(self.avg_pool(x)) +
            self.mlp(self.max_pool(x))
        )
        x = x * ca

        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa = self.sigmoid(self.spatial(torch.cat([avg_out, max_out], dim=1)))

        return x * sa

class ResNet50_CBAM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        resnet = models.resnet50(pretrained=False)
        self.features = nn.Sequential(*list(resnet.children())[:-2])
        self.cbam = CBAM(2048)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.cbam(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "Colonial",
    "Dravidian",
    "Indo-Islamic",
    "Maratha",
    "Mughal",
    "Nagara",
    "Vesara"
]

# Get the project root directory (parent of Backend)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "Artifacts", "best_resnet50_cbam.pth")

model = ResNet50_CBAM(num_classes=len(CLASS_NAMES)).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


@app.route("/classify", methods=["POST"])
def classify_and_rag():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image_file = request.files["image"]
    image = Image.open(image_file).convert("RGB")

    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # 🔹 Classification
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, pred_idx = torch.max(probs, 1)

    architecture = CLASS_NAMES[pred_idx.item()]
    confidence = round(confidence.item() * 100, 2)

    # 🔹 Build RAG question dynamically
    rag_question = (
        f"Tell me about cultural beliefs, lifestyle, and history of "
        f"{architecture} architecture in about 300 words"
    )

    # 🔹 Call your RAG pipeline
    rag_answer = ask(rag_question)

    return jsonify({
        "predicted_architecture": architecture,
        "confidence": confidence,
        "rag_response": rag_answer
    })


if __name__ == "__main__":
    app.run(debug=True)
