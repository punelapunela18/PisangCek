import os
import base64, io, json, pathlib
import numpy as np
import tensorflow as tf
from PIL import Image
from flask import Flask, jsonify, render_template, request

DIR = pathlib.Path(__file__).parent / "model"
model = tf.keras.models.load_model(DIR / "cnn_banana_final.keras")
labels = json.loads((DIR / "banana_class_labels.json").read_text())

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # maks 10 MB

def peta_pengaruh(img, x, i, awal):
    # Tutupi 7x7 kotak satu per satu, lalu lihat seberapa turun probabilitasnya
    batch = np.repeat(x, 49, axis=0)
    rata = x.mean(axis=(1, 2))[0]
    for k in range(49):
        r, c = divmod(k, 7)
        batch[k, r*32:(r+1)*32, c*32:(c+1)*32] = rata
    turun = np.clip(awal - model.predict(batch, verbose=0)[:, i], 0, None)
    maks = float(turun.max())
    peta = (turun / (maks + 1e-8)).reshape(7, 7)
    peta = np.kron(peta, np.ones((32, 32)))[..., None] * 0.65
    hasil = np.array(img) * (1 - peta) + np.array([255, 0, 0]) * peta
    buf = io.BytesIO()
    Image.fromarray(hasil.astype("uint8")).save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode(), maks

def komposisi_warna(img):
    h, s, v = [np.array(c, dtype=int) for c in img.convert("HSV").split()]
    warna = (s > 60) & (v >= 70)
    mask = {
        "Hijau": warna & (h >= 46) & (h < 120),
        "Kuning": warna & (h >= 26) & (h < 46) & (v >= 140),
        "Cokelat/gelap": (v < 70) | (warna & (h < 26) & (v < 180)),
    }
    total = sum(int(m.sum()) for m in mask.values()) or 1
    return {k: int(m.sum()) / total for k, m in mask.items()}

@app.get("/")
def index():
    return render_template("index.html")

@app.post("/predict")
def predict():
    f = request.files.get("gambar")
    if not f:
        return jsonify(error="Pilih gambar dulu."), 400
    try:
        # Sama persis dengan predict_single_image() di Colab
        img = tf.keras.utils.load_img(io.BytesIO(f.read()), target_size=(224, 224))
    except Exception:
        return jsonify(error="File tidak bisa dibaca. Gunakan JPG atau PNG."), 400
    x = np.expand_dims(tf.keras.utils.img_to_array(img) / 255.0, axis=0)
    p = model.predict(x, verbose=0)[0]
    i = int(np.argmax(p))
    gambar, maks = peta_pengaruh(img, x, i, p[i])
    return jsonify(peta=gambar, turun=maks, warna=komposisi_warna(img), label=labels[i], confidence=float(p[i]),
                   semua={l: float(v) for l, v in zip(labels, p)})

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 10000)),
        debug=False
    )
