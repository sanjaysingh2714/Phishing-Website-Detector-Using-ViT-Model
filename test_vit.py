import torch
from torchvision import transforms
from transformers import ViTForImageClassification
from PIL import Image

# Class names (IMPORTANT: same order as training)
class_names = ['legitimate', 'phishing']

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224",
    num_labels=2,
    ignore_mismatched_sizes=True
)

model.load_state_dict(torch.load("vit_model.pth", map_location=device))
model.to(device)
model.eval()

# Image preprocessing (same as training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# Load test image
image_path = "test_images/test.png"
image = Image.open(image_path).convert("RGB")
image = transform(image).unsqueeze(0).to(device)

# Prediction
with torch.no_grad():
    outputs = model(image).logits
    prediction = torch.argmax(outputs, dim=1).item()

print("🔍 Prediction:", class_names[prediction])
 