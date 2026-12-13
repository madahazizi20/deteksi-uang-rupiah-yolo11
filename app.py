"""
Aplikasi Web Deteksi & Penghitung Total Nominal Uang Rupiah (YOLO11n)
UAS Kecerdasan Buatan - D3 Manajemen Informatika, PSDKU Kediri (Polinema)
"""
import re
from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# Konfigurasi Halaman Web
st.set_page_config(
    page_title="RupiahVision AI — Deteksi & Hitung Uang Rupiah",
    page_icon="💵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS untuk tampilan modern, bersih, dan interaktif
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .hero-box {
        background: linear-gradient(135deg, #0f766e 0%, #0d9488 50%, #059669 100%);
        padding: 1.75rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px -5px rgba(13, 148, 136, 0.25);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 0.6rem;
        text-transform: uppercase;
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        opacity: 0.92;
        margin-top: 0.45rem;
        margin-bottom: 0;
    }

    .stat-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .stat-card:hover {
        transform: translateY(-2px);
        border-color: #14b8a6;
    }
    .stat-card-highlight {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(13, 148, 136, 0.08));
        border: 1.5px solid #10b981;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
    }
    .stat-label {
        font-size: 0.82rem;
        font-weight: 600;
        opacity: 0.75;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        margin-bottom: 0.35rem;
    }
    .stat-value {
        font-size: 1.65rem;
        font-weight: 800;
        margin: 0;
    }
    .stat-value-green {
        font-size: 1.75rem;
        font-weight: 800;
        color: #10b981;
        margin: 0;
    }

    .denom-pill {
        display: inline-block;
        background: rgba(20, 184, 166, 0.12);
        border: 1px solid rgba(20, 184, 166, 0.35);
        color: #2dd4bf;
        padding: 0.25rem 0.65rem;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0.2rem 0.15rem;
    }

    .img-header {
        font-size: 1rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }

    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "runs" / "rupiah_yolo11n" / "weights" / "best.pt"

NOMINAL_MAP = {
    "1000 Rupiah": 1000,
    "2000 Rupiah": 2000,
    "5000 Rupiah": 5000,
    "10.000 Rupiah": 10000,
    "20.000 Rupiah": 20000,
    "50.000 Rupiah": 50000,
    "75.000 Rupiah": 75000,
    "100.000 Rupiah": 100000,
}


def parse_nominal(class_name: str) -> int:
    if class_name in NOMINAL_MAP:
        return NOMINAL_MAP[class_name]
    digits = re.sub(r"[^0-9]", "", class_name)
    return int(digits) if digits else 0


@st.cache_resource
def load_model(path: Path):
    return YOLO(str(path))


# --- HERO HEADER ---
st.markdown("""
<div class="hero-box">
    <div class="hero-badge">AI Computer Vision • YOLO11n</div>
    <h1 class="hero-title">💵 RupiahVision AI</h1>
    <p class="hero-subtitle">
        Deteksi otomatis pecahan uang kertas Rupiah secara real-time, kalkulasi total nominal instan, dan asisten suara untuk aksesibilitas.
    </p>
</div>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### ⚙️ Kontrol Deteksi")
    conf_thresh = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.40,
        step=0.05,
        help="Semakin tinggi nilainya, semakin ketat model dalam menyaring objek yang meragukan.",
    )
    img_size = st.selectbox(
        "Resolusi Inferensi (imgsz)",
        [480, 640],
        index=0,
        help="480px lebih cepat di CPU; 640px lebih detail untuk uang berukuran kecil.",
    )

    st.divider()
    st.markdown("### 💳 8 Pecahan Didukung")
    st.markdown("""
    <div>
        <span class="denom-pill">Rp 1.000</span>
        <span class="denom-pill">Rp 2.000</span>
        <span class="denom-pill">Rp 5.000</span>
        <span class="denom-pill">Rp 10.000</span>
        <span class="denom-pill">Rp 20.000</span>
        <span class="denom-pill">Rp 50.000</span>
        <span class="denom-pill">Rp 75.000</span>
        <span class="denom-pill">Rp 100.000</span>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.caption(
        "📌 **UAS Kecerdasan Buatan 2026**  \n"
        "Prodi D3 Manajemen Informatika  \n"
        "PSDKU Kota Kediri — Polinema"
    )

# Validasi model
if not MODEL_PATH.exists():
    st.error(
        f"File model tidak ditemukan di `{MODEL_PATH}`.\n\n"
        "Pastikan file `best.pt` sudah berada di folder tersebut."
    )
    st.stop()

model = load_model(MODEL_PATH)

# --- AREA INPUT ---
tab_upload, tab_cam = st.tabs(["📁 Unggah Foto Uang", "📷 Scan via Kamera / Webcam"])

input_image = None
with tab_upload:
    uploaded = st.file_uploader(
        "Tarik & lepas foto uang Rupiah ke sini, atau klik Browse (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
    )
    if uploaded is not None:
        input_image = Image.open(uploaded).convert("RGB")

with tab_cam:
    cam_photo = st.camera_input("Arahkan uang kertas ke kamera lalu ambil foto")
    if cam_photo is not None:
        input_image = Image.open(cam_photo).convert("RGB")

# --- AREA HASIL DETEKSI ---
if input_image is not None:
    with st.spinner("🔍 Menganalisis lembaran uang Rupiah..."):
        img_bgr = cv2.cvtColor(np.array(input_image), cv2.COLOR_RGB2BGR)
        results = model.predict(source=img_bgr, conf=conf_thresh, imgsz=img_size, verbose=False)
        res = results[0]
        plotted_rgb = cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)

    st.markdown("---")
    col_in, col_out = st.columns(2, gap="large")

    with col_in:
        with st.container(border=True):
            st.markdown('<div class="img-header">🖼️ Citra Asli (Input)</div>', unsafe_allow_html=True)
            st.image(input_image, use_container_width=True)

    with col_out:
        with st.container(border=True):
            st.markdown('<div class="img-header">🎯 Hasil Deteksi YOLO11n</div>', unsafe_allow_html=True)
            st.image(plotted_rgb, use_container_width=True)

    # Ringkasan & Kalkulasi Nominal
    st.markdown("### 🧾 Ringkasan & Kalkulasi Total Nominal")
    boxes = res.boxes

    if boxes is None or len(boxes) == 0:
        st.warning(
            "Belum ada uang kertas Rupiah yang terdeteksi pada gambar ini. "
            "Coba geser **Confidence Threshold** ke angka lebih rendah (misal `0.25`) di sidebar kiri atau pastikan pencahayaan cukup."
        )
    else:
        rincian_count = {}
        rincian_subtotal = {}
        detail_rows = []
        total_uang = 0

        for idx, box in enumerate(boxes, start=1):
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]
            nominal = parse_nominal(label)

            total_uang += nominal
            rincian_count[label] = rincian_count.get(label, 0) + 1
            rincian_subtotal[label] = rincian_subtotal.get(label, 0) + nominal

            detail_rows.append({
                "No": idx,
                "Pecahan Terdeteksi": label,
                "Tingkat Keyakinan": f"{conf * 100:.1f}%",
                "Nominal Satuan": f"Rp {nominal:,}".replace(",", "."),
            })

        total_fmt = f"Rp {total_uang:,}".replace(",", ".")

        # 3 Kartu KPI Modern
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">Total Lembar</div>
                <p class="stat-value">{len(boxes)} Lembar</p>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">Variasi Pecahan</div>
                <p class="stat-value">{len(rincian_count)} Jenis</p>
            </div>
            """, unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="stat-card-highlight">
                <div class="stat-label">Total Nilai Uang</div>
                <p class="stat-value-green">{total_fmt}</p>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        # Rekap per jenis pecahan + Tabel detail tiap lembar
        col_rekap, col_tabel = st.columns([1, 1.3], gap="large")

        with col_rekap:
            with st.container(border=True):
                st.markdown("**📊 Rekapitulasi per Pecahan**")
                for pecahan, jml in rincian_count.items():
                    sub_fmt = f"Rp {rincian_subtotal[pecahan]:,}".replace(",", ".")
                    st.markdown(f"- **{pecahan}** × `{jml} lembar` = **{sub_fmt}**")

                # Tombol Suara Aksesibilitas
                teks_suara = f"Terdeteksi {len(boxes)} lembar uang dengan total nilai {total_uang} rupiah."
                st.components.v1.html(
                    f"""
                    <button onclick="
                        window.speechSynthesis.cancel();
                        const u = new SpeechSynthesisUtterance('{teks_suara}');
                        u.lang = 'id-ID';
                        window.speechSynthesis.speak(u);
                    "
                    style="
                        width: 100%;
                        margin-top: 8px;
                        padding: 11px 16px;
                        background: linear-gradient(135deg, #0f766e, #10b981);
                        color: white;
                        font-weight: 600;
                        border: none;
                        border-radius: 10px;
                        cursor: pointer;
                        font-size: 14px;
                        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.25);
                    ">
                        🔊 Bacakan Total Nominal (Suara)
                    </button>
                    """,
                    height=62,
                )

        with col_tabel:
            with st.container(border=True):
                st.markdown("**📋 Detail Setiap Objek Terdeteksi**")
                st.dataframe(detail_rows, use_container_width=True, hide_index=True)

else:
    with st.container(border=True):
        st.markdown(
            "👋 **Siap Mendeteksi!** Pilih tab **Unggah Foto Uang** atau **Scan via Kamera / Webcam** di atas untuk mulai menguji model."
        )
