from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import io

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# Load pre-trained ResNet50
model = models.resnet50(pretrained=True)
model.eval()  # Set model to evaluation mode

# Image preprocessing pipeline
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Fake mapping function (ImageNet → Medical classes)
def map_to_medical_classes(output_tensor):
    probs = torch.nn.functional.softmax(output_tensor[0], dim=0)

    # Take 3 arbitrary slices to simulate classes
    pneumonia_score = torch.sum(probs[:333]).item()
    normal_score = torch.sum(probs[333:666]).item()
    tumor_score = torch.sum(probs[666:]).item()

    total = pneumonia_score + normal_score + tumor_score

    pneumonia_pct = int((pneumonia_score / total) * 100)
    normal_pct = int((normal_score / total) * 100)
    tumor_pct = int((tumor_score / total) * 100)

    return {
        "Pneumonia": pneumonia_pct,
        "Normal": normal_pct,
        "Tumor": tumor_pct
    }

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']

    try:
        image = Image.open(io.BytesIO(file.read())).convert('RGB')
        image = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = model(image)

        scores = map_to_medical_classes(output)

        # Get top prediction
        top_class = max(scores, key=scores.get)
        confidence = scores[top_class]

        result_text = f"{top_class} Detected" if top_class != "Normal" else "Normal — No Finding"

        return jsonify({
            "top_prediction": result_text,
            "confidence": confidence,
            "scores": scores
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)