"""Build mixed face+body dataset from GitHub repo images, inside Colab.

Privacy: prints counts only, never filenames. No image display.
Output (Drive): rg-face-body-dataset/ with image+caption pairs:
  face_XXX.jpg  "rgstyle woman, close-up portrait, detailed face"
  body_XXX.jpg  "rgstyle woman, full body portrait"
  half_XXX.jpg  "rgstyle woman, half body portrait"
"""
import os, subprocess, sys, shutil, glob

print("installing opencv/pillow...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "opencv-python-headless", "pillow"], check=True)
print("imports ok", flush=True)

import cv2
from PIL import Image

REPO = os.environ.get("GITHUB_REPO_URL", "riyan-dev-786/Model")
BRANCH = os.environ.get("GITHUB_BRANCH", "main")
OUT = os.environ.get("OUTPUT_DIR", "/content/drive/MyDrive/rg-face-body-dataset")
SIZE = int(os.environ.get("SIZE", "768"))

src = "/content/facecrop-src"
shutil.rmtree(src, ignore_errors=True)
print("cloning source repo...", flush=True)
r = subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH,
                    f"https://github.com/{REPO}.git", src],
                   capture_output=True, text=True)
if r.returncode != 0:
    print("CLONE FAILED:", (r.stderr or "")[-500:], flush=True)
    sys.exit(3)
print("clone ok", flush=True)

exts = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")
files = []
for e in exts:
    files += glob.glob(os.path.join(src, "**", e), recursive=True)
    files += glob.glob(os.path.join(src, "**", e.upper()), recursive=True)
files = sorted(set(files))
print(f"source images: {len(files)}", flush=True)

os.makedirs(OUT, exist_ok=True)
for old in glob.glob(os.path.join(OUT, "*")):
    os.remove(old)

cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def save_square(img, path):
    img = img.convert("RGB")
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2,
                    (w + side) // 2, (h + side) // 2))
    img.resize((SIZE, SIZE), Image.LANCZOS).save(path, quality=95)

n_face = n_body = n_half = n_torso = n_skip = 0
for i, f in enumerate(files):
    try:
        pil = Image.open(f).convert("RGB")
    except Exception:
        n_skip += 1
        continue
    w, h = pil.size
    # full body (original, center square)
    save_square(pil, os.path.join(OUT, f"body_{i:03d}.jpg"))
    open(os.path.join(OUT, f"body_{i:03d}.txt"), "w").write(
        "rgstyle woman, full body portrait, studio light")
    n_body += 1
    # half body: top 62% square-ish crop
    half = pil.crop((0, 0, w, int(h * 0.62)))
    save_square(half, os.path.join(OUT, f"half_{i:03d}.jpg"))
    open(os.path.join(OUT, f"half_{i:03d}.txt"), "w").write(
        "rgstyle woman, half body portrait, studio light")
    n_half += 1
    # body close-up: torso/pose crop (middle band)
    torso = pil.crop((0, int(h * 0.18), w, int(h * 0.88)))
    save_square(torso, os.path.join(OUT, f"torso_{i:03d}.jpg"))
    open(os.path.join(OUT, f"torso_{i:03d}.txt"), "w").write(
        "rgstyle woman, body close-up, pose, studio light")
    n_torso += 1
    # face crop via Haar detection on grayscale
    mat = cv2.imread(f)
    if mat is None:
        continue
    gray = cv2.cvtColor(mat, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1,
                                     minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        continue
    x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
    cx, cy = x + fw / 2, y + fh / 2
    side = max(fw, fh) * 2.4
    x0 = max(0, int(cx - side / 2)); y0 = max(0, int(cy - side / 2))
    x1 = min(w, int(cx + side / 2)); y1 = min(h, int(cy + side / 2))
    if x1 - x0 < 80 or y1 - y0 < 80:
        continue
    crop = pil.crop((x0, y0, x1, y1))
    save_square(crop, os.path.join(OUT, f"face_{i:03d}.jpg"))
    open(os.path.join(OUT, f"face_{i:03d}.txt"), "w").write(
        "rgstyle woman, close-up portrait, detailed face, studio light")
    n_face += 1

shutil.rmtree(src, ignore_errors=True)
print(f"DONE dataset: face={n_face} half={n_half} torso={n_torso} body={n_body} "
      f"total={n_face + n_half + n_torso + n_body} skipped={n_skip} -> {OUT}", flush=True)
