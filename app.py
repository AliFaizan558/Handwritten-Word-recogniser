import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import streamlit as st
from PIL import Image, ImageOps

MEAN, STD = 0.1307, 0.3081

try:
    from spellchecker import SpellChecker
    _spell = SpellChecker()
except Exception:
    _spell = None


class CNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def get_ink(img):
    """Return (rgb image, binary ink mask where ink = 255)."""
    if isinstance(img, dict):
        img = img.get("composite", img.get("image"))
    if img is None:
        return None, None
    arr = np.array(img)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.shape[2] == 4:
        alpha = arr[..., 3:4].astype(np.float32) / 255.0
        arr = (arr[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    arr = np.ascontiguousarray(arr[..., :3])

    # Downscale very large photos
    h, w = arr.shape[:2]
    if max(h, w) > 1200:
        s = 1200.0 / max(h, w)
        arr = cv2.resize(arr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    light_background = np.median(gray) > 127
    mode = cv2.THRESH_BINARY_INV if light_background else cv2.THRESH_BINARY
    _, ink = cv2.threshold(gray, 0, 255, mode + cv2.THRESH_OTSU)

    # Zero out outer border so screen/photo edges and shadows do not form long lines/boxes
    ih, iw = ink.shape[:2]
    pad = max(8, int(0.02 * min(ih, iw)))
    ink[:pad, :] = 0
    ink[-pad:, :] = 0
    ink[:, :pad] = 0
    ink[:, -pad:] = 0

    return arr, ink


def merge_boxes(boxes):
    """Merge boxes that overlap horizontally (e.g. the dot of an i with its stem)."""
    boxes = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                overlap = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
                if overlap > 0.5 * min(a[2], b[2]):
                    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                    x1 = max(a[0] + a[2], b[0] + b[2])
                    y1 = max(a[1] + a[3], b[1] + b[3])
                    boxes[i] = [x0, y0, x1 - x0, y1 - y0]
                    boxes.pop(j)
                    changed = True
                    break
            if changed:
                break
    return boxes


def segment_letters(ink):
    """Find letter bounding boxes, sorted left to right."""
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_boxes = [cv2.boundingRect(c) for c in contours]
    if not raw_boxes:
        return []

    # Filter out extreme aspect ratios and tiny/empty boxes before merging
    ih, iw = ink.shape[:2]
    filtered = []
    for (x, y, w, h) in raw_boxes:
        if w < 3 or h < 6 or w * h < 30:
            continue
        if h > 0.85 * ih or w > 0.85 * iw:
            continue
        aspect_hw = h / max(w, 1)
        aspect_wh = w / max(h, 1)
        if aspect_hw > 7.5 or aspect_wh > 4.0:
            continue
        area = w * h
        ink_pixels = cv2.countNonZero(ink[y:y + h, x:x + w])
        if ink_pixels < 0.12 * area:
            continue
        filtered.append([x, y, w, h])

    if not filtered:
        return []

    boxes = merge_boxes(filtered)
    max_h = max(b[3] for b in boxes)
    boxes = [b for b in boxes if b[3] >= 0.30 * max_h and b[2] * b[3] >= 30]
    return sorted(boxes, key=lambda b: b[0])


def letter_array(ink, box):
    """Crop one letter, scale longest side to 20px, centre it on a 28x28 canvas."""
    x, y, w, h = box
    crop = ink[y:y + h, x:x + w]
    k = max(1, int(round(max(w, h) / 28)))
    if k > 1:
        crop = cv2.dilate(crop, np.ones((k, k), np.uint8))
    s = 20.0 / max(w, h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    top, left = (28 - nh) // 2, (28 - nw) // 2
    canvas[top:top + nh, left:left + nw] = small
    return canvas.astype(np.float32) / 255.0


def recognize_word(img, model, classes, device, letters_only=True, spellcheck=False):
    """Returns (annotated image, word text, table rows)."""
    arr, ink = get_ink(img)
    if arr is None:
        return None, "Nothing to read", []
    boxes = segment_letters(ink)
    if not boxes:
        return arr, "No letters found", []

    batch = np.stack([letter_array(ink, b) for b in boxes])
    x = (torch.tensor(batch).unsqueeze(1) - MEAN) / STD

    model.eval()
    with torch.no_grad():
        logits = model(x.to(device))
        if letters_only:
            digit_idx = [i for i, c in enumerate(classes) if c.isdigit()]
            if digit_idx:
                logits[:, digit_idx] = float("-inf")
        probs = F.softmax(logits, dim=1).cpu().numpy()

    preds = probs.argmax(1)
    letters = [classes[p] for p in preds]
    word = "".join(letters)

    annotated = arr.copy()
    scale = max(0.6, annotated.shape[0] / 350.0)
    for (bx, by, bw, bh), ch in zip(boxes, letters):
        cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (0, 180, 0), 2)
        cv2.putText(annotated, ch, (bx, max(15, by - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (220, 0, 0), 2, cv2.LINE_AA)

    rows = [[i + 1, ch, f"{probs[i, p] * 100:.1f}%"] for i, (ch, p) in enumerate(zip(letters, preds))]

    result = word
    if spellcheck and _spell is not None and word.isalpha():
        fixed = _spell.correction(word.lower())
        if fixed and fixed.lower() != word.lower():
            result = f"{word}  →  {fixed.upper()} (spell-corrected)"
    return annotated, result, rows


st.set_page_config(page_title="Handwritten Word Recognition", page_icon="📝")


@st.cache_resource
def load_model():
    device = torch.device("cpu")
    ckpt = torch.load("handwritten_cnn.pt", map_location=device)
    classes = ckpt["classes"]
    model = CNN(len(classes)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, classes, device


model, CLASSES, device = load_model()

st.title("📝 Handwritten Word Recognition")
st.write("Segments a word into letters and classifies each one with a CNN. "
         "Works best with dark, neat block letters with gaps between them, on plain paper.")

col1, col2 = st.columns(2)
letters_only = col1.checkbox("Letters only (ignore digits)", value=True)
spellcheck = col2.checkbox("Spell-correct result", value=False)

tab_up, tab_cam = st.tabs(["Upload photo", "Use camera"])
with tab_up:
    uploaded = st.file_uploader("Photo of a handwritten word", type=["png", "jpg", "jpeg"])
with tab_cam:
    snapshot = st.camera_input("Take a picture of the word")

source = uploaded or snapshot
if source is not None:
    pil = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    annotated, result, rows = recognize_word(np.array(pil), model, CLASSES, device, letters_only, spellcheck)
    st.subheader(f"Predicted word: {result}")
    st.image(annotated, caption="Segmented letters", use_container_width=True)
    if rows:
        st.dataframe([{"#": r[0], "Letter": r[1], "Confidence": r[2]} for r in rows], hide_index=True)