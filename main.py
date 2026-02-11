from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import torch
from torchvision import models, transforms
from PIL import Image
import io

MODEL_PATH = "cancer_model.pth"
DEVICE = torch.device("cpu")

app = FastAPI(title="CT-Scan Cancer Detector")

# Setup CORS 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading Model...")
try:
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    class_names = checkpoint['class_names']
    
    # Setup Arsitektur ResNet50
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))
    
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    print(f"Model Ready! Classes: {class_names}")
except Exception as e:
    print(f"Error Loading Model: {e}")
    class_names = [] # Fallback

# Transformasi Gambar
img_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Validasi tipe file
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File harus berupa gambar")
    
    try:
        # Baca gambar
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Preprocess
        tensor = img_transform(image).unsqueeze(0).to(DEVICE)
        
        # Inference
        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            score, preds = torch.max(probs, 1)
        
        predicted_idx = preds.item()
        confidence = score.item() * 100
        raw_label = class_names[predicted_idx]
        
        return JSONResponse({
            "success": True,
            "raw_label": raw_label,
            "confidence": confidence
        })
        
    except Exception as e:
        return JSONResponse({
            "success": False,
            "error": str(e)
        }, status_code=500)

# Mount folder static agar index.html bisa diakses
app.mount("/", StaticFiles(directory="static", html=True), name="static")

# Run Main.py
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)