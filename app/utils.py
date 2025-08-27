import os
from PIL import Image, ImageEnhance, UnidentifiedImageError

UPLOAD_DIR = "data/uploads"
EDIT_DIR = "data/edits"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(EDIT_DIR, exist_ok=True)

def save_upload(file_bytes, filename):
    path = os.path.join(UPLOAD_DIR, filename)
    with open(path, "wb") as f:
        f.write(file_bytes)
    return path

def auto_edit(image_path: str) -> str:
    try:
        # Open and normalize image
        img = Image.open(image_path).convert("RGB")   # convert handles PNG/JPEG
    except UnidentifiedImageError:
        raise ValueError(f"Unsupported image format for {image_path}")

    # Basic edits
    img = ImageEnhance.Brightness(img).enhance(1.05)
    img = ImageEnhance.Contrast(img).enhance(1.1)

    # Always save as JPEG for consistency
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(EDIT_DIR, f"{base_name}.jpeg")
    img.save(out_path, format="JPEG", quality=85)

    return out_path
