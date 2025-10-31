from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoProcessor, AutoModel
import torch, base64
from PIL import Image
from io import BytesIO

# โมเดล SigLIP (ข้อความ+รูป) แนะนำรุ่นทั่วไป
MODEL_NAME = "google/siglip-base-patch16-224"
TEXT_DIM = 512
IMAGE_DIM = 512

processor = AutoProcessor.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()

app = FastAPI()

def pad_or_trim(vec, dim):
    if vec.shape[-1] < dim:
        out = torch.zeros(dim, dtype=vec.dtype)
        out[:vec.shape[-1]] = vec
        return out
    return vec[:dim]

class TextIn(BaseModel):
    text: str

class ImageIn(BaseModel):
    image_b64: str  # base64 of image bytes (png/jpg)

@app.post("/embed")
def embed_text(payload: TextIn):
    with torch.no_grad():
        inputs = processor(text=payload.text, return_tensors="pt", padding=True)
        out = model.get_text_features(**inputs)  # shape: [1, D]
        vec = torch.nn.functional.normalize(out, dim=-1).squeeze(0)
        vec = pad_or_trim(vec, TEXT_DIM).tolist()
        return {"embedding": vec}

@app.post("/embed_image_b64")
def embed_image(payload: ImageIn):
    raw = base64.b64decode(payload.image_b64)
    img = Image.open(BytesIO(raw)).convert("RGB")
    with torch.no_grad():
        inputs = processor(images=img, return_tensors="pt")
        out = model.get_image_features(**inputs)  # shape: [1, D]
        vec = torch.nn.functional.normalize(out, dim=-1).squeeze(0)
        vec = pad_or_trim(vec, IMAGE_DIM).tolist()
        return {"embedding": vec}

@app.get("/healthz")
def healthz():
    return {"ok": True}
