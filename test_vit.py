import torch
import timm
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# Class names (same order as training)
class_names = ['legit', 'phishing']

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model (SAME as training)
model = timm.create_model("deit_small_patch16_224", pretrained=False)
model.head = nn.Linear(model.head.in_features, 2)
model.load_state_dict(torch.load("vit_model.pth", map_location=device))
model.to(device)
model.eval()

# SAME preprocessing as training
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# Load image
image_path = "test_images/test.png"
image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0).to(device)

# Prediction
with torch.no_grad():
    outputs = model(image)
    probs = torch.softmax(outputs, dim=1)
    conf, pred = torch.max(probs, 1)

print("🔍 Prediction:", class_names[pred.item()])
print("🎯 Confidence:", conf.item())
