import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

KEYPOINT_IDX = {"kepala": 4, "bahu": 6, "pinggul": 12}  # telinga, bahu, pinggul kanan (COCO)
URUTAN = ["kepala", "bahu", "pinggul"]
CONF_MIN = 0.25
UKURAN = 640  # dataset latih berukuran 640x640


@st.cache_resource
def muat_model():
    pose = YOLO("yolo11n-pose.pt")  # otomatis diunduh saat pertama kali
    simpan = joblib.load("knn_postur_duduk.joblib")
    return pose, simpan["model"], simpan["fitur"]


def hitung_sudut(a, b, c):
    v1, v2 = np.asarray(a) - b, np.asarray(c) - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def hitung_fitur(pts, w, h):
    kepala, bahu, pinggul = pts
    fitur = {}
    for nama, (x, y) in zip(URUTAN, pts):
        fitur[f"{nama}_x"] = x / w
        fitur[f"{nama}_y"] = y / h
    bawah_bahu = np.array([bahu[0], bahu[1] + 100])
    fitur["sudut_torso"] = hitung_sudut(pinggul, bahu, bawah_bahu)
    fitur["sudut_leher"] = hitung_sudut(kepala, bahu, pinggul)
    return fitur


def gambar_keypoint(img_bgr, pts):
    img = img_bgr.copy()
    p = [tuple(int(v) for v in q) for q in pts]
    for a, b in zip(p[:-1], p[1:]):
        cv2.line(img, a, b, (0, 255, 255), 3)
    for nama, q in zip(URUTAN, p):
        cv2.circle(img, q, 8, (0, 0, 255), -1)
        cv2.putText(img, nama, (q[0] + 10, q[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def prediksi(pil_img, pose, knn, fitur_cols):
    # Samakan dengan data latih: RGB -> BGR, ukuran 640x640
    img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, (UKURAN, UKURAN))

    hasil = pose(img, verbose=False)[0]
    if hasil.keypoints is None or len(hasil.boxes) == 0:
        return None
    i = int(hasil.boxes.conf.argmax())
    xy = hasil.keypoints.xy[i].cpu().numpy()
    cf = hasil.keypoints.conf[i].cpu().numpy()
    idx = [KEYPOINT_IDX[n] for n in URUTAN]
    if min(cf[j] for j in idx) < CONF_MIN:
        return None
    pts = [xy[j] for j in idx]

    f = hitung_fitur(pts, UKURAN, UKURAN)
    X = pd.DataFrame([f])[fitur_cols]
    label = knn.predict(X)[0]
    prob = dict(zip(knn.classes_, knn.predict_proba(X)[0]))
    return label, prob, f, gambar_keypoint(img, pts)


# ------------------------------ UI ------------------------------
st.set_page_config(page_title="Cukurukuk · Klasifikasi Postur Duduk", page_icon="🪑")
st.markdown(
    "<h1 style='text-align:center; margin-bottom:0;'>🪑 Cukurukuk</h1>"
    "<p style='text-align:center; font-size:1.15rem; margin-top:0.2rem;'>"
    "Klasifikasi Postur Duduk dengan YOLO11-Pose dan KNN</p>",
    unsafe_allow_html=True,
)
st.caption("YOLO11n-pose + KNN (k=39, Manhattan, distance) · Proyek Akhir Computer Vision · Kelompok 3")
st.divider()

pose, knn, fitur_cols = muat_model()

sumber = st.radio("Sumber gambar", ["Upload gambar", "Kamera"], horizontal=True)
file = (st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png"])
        if sumber == "Upload gambar" else st.camera_input("Ambil foto"))
st.info("Tips: foto dari **samping kanan**, kepala sampai pinggul terlihat jelas.")

if file is not None:
    with st.spinner("Mendeteksi keypoint..."):
        out = prediksi(Image.open(file), pose, knn, fitur_cols)

    if out is None:
        st.error("Orang atau keypoint (telinga, bahu, pinggul kanan) tidak terdeteksi. "
                 "Coba foto lain dari samping.")
    else:
        label, prob, f, vis = out
        col1, col2 = st.columns([3, 2])
        col1.image(vis, caption="Keypoint terdeteksi", use_container_width=True)
        with col2:
            if label == "Good":
                st.success(f"### ✅ Postur BAIK\nKeyakinan {prob['Good']*100:.0f}%")
            else:
                st.error(f"### ⚠️ Postur BURUK\nKeyakinan {prob['Bad']*100:.0f}%")
            st.metric("Sudut torso", f"{f['sudut_torso']:.1f}°", help="0° = punggung tegak")
            st.metric("Sudut leher", f"{f['sudut_leher']:.1f}°", help="~180° = kepala sejajar badan")
            st.progress(float(prob["Good"]), text=f"Good {prob['Good']*100:.0f}% · Bad {prob['Bad']*100:.0f}%")
