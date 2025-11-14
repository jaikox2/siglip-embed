from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoProcessor, AutoModel, AutoTokenizer
import torch, base64
from PIL import Image
from io import BytesIO

# โมเดล SigLIP (ข้อความ+รูป) แนะนำรุ่นทั่วไป
IMAGE_MODEL_NAME = "google/siglip-base-patch16-224"
IMAGE_DIM = 1512

# โมเดลข้อความที่รองรับหลายภาษา (Sentence Transformers)
TEXT_MODEL_NAME = "sentence-transformers/distiluse-base-multilingual-cased-v2"
TEXT_DIM = 1512

processor = AutoProcessor.from_pretrained(IMAGE_MODEL_NAME)
image_model = AutoModel.from_pretrained(IMAGE_MODEL_NAME)
image_model.eval()

text_tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
text_model = AutoModel.from_pretrained(TEXT_MODEL_NAME)
text_model.eval()

app = FastAPI()

def pad_or_trim(vec, dim):
    if vec.shape[-1] < dim:
        out = torch.zeros(dim, dtype=vec.dtype)
        out[:vec.shape[-1]] = vec
        return out
    return vec[:dim]

def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand_as(last_hidden_state)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts

class TextIn(BaseModel):
    text: str

class ImageIn(BaseModel):
    image_b64: str  # base64 of image bytes (png/jpg)

class ImagesIn(BaseModel):
    images_b64: list[str]

@app.post("/embed")
def embed_text(payload: TextIn):
    with torch.no_grad():
        inputs = text_tokenizer(payload.text, return_tensors="pt", padding=True, truncation=True)
        outputs = text_model(**inputs)
        pooled = mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
        vec = torch.nn.functional.normalize(pooled, dim=-1).squeeze(0)
        vec = pad_or_trim(vec, TEXT_DIM).tolist()
        return {"embedding": vec}

@app.post("/embed_image_b64")
def embed_image(payload: ImageIn):
    raw = base64.b64decode(payload.image_b64)
    img = Image.open(BytesIO(raw)).convert("RGB")
    with torch.no_grad():
        inputs = processor(images=img, return_tensors="pt")
        out = image_model.get_image_features(**inputs)  # shape: [1, D]
        vec = torch.nn.functional.normalize(out, dim=-1).squeeze(0)
        vec = pad_or_trim(vec, IMAGE_DIM).tolist()
        return {"embedding": vec}

@app.post("/embed_images_b64")
def embed_images(payload: ImagesIn):
    if not payload.images_b64:
        return {"embeddings": []}
    images = []
    for idx, image_b64 in enumerate(payload.images_b64):
        try:
            raw = base64.b64decode(image_b64)
            images.append(Image.open(BytesIO(raw)).convert("RGB"))
        except Exception as exc:  # pragma: no cover - handled via FastAPI
            raise HTTPException(status_code=400, detail=f"invalid image at index {idx}: {exc}") from exc
    with torch.no_grad():
        inputs = processor(images=images, return_tensors="pt")
        out = image_model.get_image_features(**inputs)  # shape: [N, D]
        out = torch.nn.functional.normalize(out, dim=-1)
        embeddings = [pad_or_trim(vec, IMAGE_DIM).tolist() for vec in out]
        return {"embeddings": embeddings}

@app.get("/healthz")
def healthz():
    return {"ok": True}
