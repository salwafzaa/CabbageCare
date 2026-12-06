from __future__ import annotations

import base64
import csv
import hashlib
import html
from datetime import datetime
from io import BytesIO, StringIO
from pathlib import Path
from textwrap import dedent
from zoneinfo import ZoneInfo

import streamlit as st
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO


# -----------------------------------------------------------------------------
# Konfigurasi aplikasi
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best.pt"
MAX_IMAGE_SIZE_MB = 10
LOCAL_TIMEZONE = ZoneInfo("Asia/Jakarta")

st.set_page_config(
    page_title="CabbageCare | Klasifikasi Kondisi Kubis",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Styling: dashboard responsif dengan nuansa aplikasi pertanian modern
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
      :root {
        --cc-primary: #23834B;
        --cc-dark: #173F2B;
        --cc-sage: #EAF2E9;
        --cc-bg: #F5F8F3;
        --cc-surface: #FFFFFF;
        --cc-text: #24352A;
        --cc-muted: #78877B;
        --cc-border: #E3EAE1;
      }
      html, body, [class*="css"] { font-family: Inter, "Plus Jakarta Sans", sans-serif; }
      .stApp { background: var(--cc-bg); color: var(--cc-text); }
      [data-testid="stMainBlockContainer"] { max-width: 1240px; padding: 1.35rem 1.75rem 2rem; }
      [data-testid="stSidebar"] {
        background: var(--cc-surface);
        border-right: 1px solid var(--cc-border);
      }
      [data-testid="stSidebar"][style*="width: 300px"] {
        width: 260px !important; min-width: 260px !important; max-width: 260px !important;
      }
      [data-testid="stSidebar"] > div:first-child { padding: 1.1rem .9rem; }
      .brand-mark {
        display: inline-flex; align-items: center; justify-content: center;
        width: 2.5rem; height: 2.5rem; border-radius: 12px;
        background: var(--cc-sage); color: var(--cc-primary); margin-right: .65rem;
        vertical-align: middle;
      }
      .brand-mark svg { width: 1.5rem; height: 1.5rem; }
      .brand-name { color: var(--cc-dark); font-size: 1.15rem; font-weight: 750; }
      .brand-description { color: var(--cc-muted); font-size: .8rem; line-height: 1.45; margin: .55rem 0 1.2rem; }
      .nav-label, .eyebrow {
        color: var(--cc-muted); font-size: .72rem; font-weight: 750;
        letter-spacing: .09em; text-transform: uppercase;
      }
      .st-key-navigation-menu [data-testid="stVerticalBlock"] { gap: .3rem; }
      [data-testid="stSidebar"] [data-testid="stButton"] > button {
        justify-content: flex-start !important; text-align: left !important; border-radius: 10px;
        min-height: 2.55rem; padding: .45rem .65rem; font-weight: 600;
      }
      [data-testid="stSidebar"] [data-testid="stButton"] > button > div {
        justify-content: flex-start !important; width: 100%;
      }
      [data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"] {
        box-shadow: none;
      }
      .page-heading { margin: .1rem 0 1rem; }
      .page-heading h1 { color: var(--cc-dark); font-size: clamp(1.6rem, 2.7vw, 2rem); margin: .2rem 0 .35rem; }
      .page-heading p { color: var(--cc-muted); margin: 0; max-width: 760px; }
      .st-key-hero-section {
        background: var(--cc-dark); border-radius: 18px; color: white;
        min-height: 220px; padding: 1.25rem 1.5rem; margin: .15rem 0 1rem;
      }
      .st-key-hero-section h1 { color: white; font-size: clamp(1.55rem, 2.6vw, 2rem); line-height: 1.15; margin: .25rem 0 .45rem; }
      .st-key-hero-section p { color: #E1EEE3; max-width: 650px; font-size: .95rem; line-height: 1.5; margin: 0; }
      .hero-eyebrow { color: #B8D7C0; font-size: .72rem; font-weight: 750; letter-spacing: .1em; }
      .st-key-hero-section [data-testid="stButton"] { margin-top: .2rem; }
      div[data-testid="stMetric"] {
        background: var(--cc-surface); border: 1px solid var(--cc-border);
        padding: 1rem 1.1rem; border-radius: 15px;
        box-shadow: 0 4px 14px rgba(23, 63, 43, .04);
      }
      .stat-card {
        background: var(--cc-surface); border: 1px solid var(--cc-border);
        border-radius: 14px; padding: .8rem 1rem; height: 100px;
        display: flex; flex-direction: column; justify-content: space-between;
        box-shadow: 0 4px 14px rgba(23, 63, 43, .04);
      }
      .stat-top { display: flex; align-items: center; justify-content: space-between; gap: .5rem; }
      .stat-label { color: var(--cc-muted); font-size: .82rem; font-weight: 600; }
      .stat-icon {
        width: 2rem; height: 2rem; border-radius: 10px; background: var(--cc-sage);
        color: var(--cc-primary); display: inline-flex; align-items: center; justify-content: center;
      }
      .stat-value { color: var(--cc-dark); font-size: 1.85rem; line-height: 1.15; font-weight: 750; overflow-wrap: anywhere; }
      .stat-latest { font-size: 1rem; }
      .feature-card { min-height: 88px; }
      .feature-card h3 {
        color: var(--cc-dark); font-size: .95rem; min-height: 1.4em;
        margin: .1rem 0 .25rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
      }
      .feature-card p {
        color: var(--cc-muted); font-size: .85rem; line-height: 1.4; min-height: 2.8em;
        margin-bottom: .2rem; display: -webkit-box; -webkit-line-clamp: 2;
        -webkit-box-orient: vertical; overflow: hidden;
      }
      .st-key-quick-card-analysis, .st-key-quick-card-guide, .st-key-quick-card-history {
        background: var(--cc-surface); border: 1px solid var(--cc-border);
        border-radius: 14px; padding: .8rem .9rem; box-sizing: border-box;
        box-shadow: 0 4px 14px rgba(23, 63, 43, .04);
      }
      .result-card {
        background: var(--cc-surface); border: 1px solid var(--cc-border);
        border-radius: 15px; padding: 1.1rem; margin: .2rem 0 .75rem;
        box-shadow: 0 8px 24px rgba(23, 63, 43, .06);
      }
      .result-class { color: var(--cc-dark); font-size: 1.45rem; font-weight: 750; margin: .35rem 0 .7rem; overflow-wrap: anywhere; }
      .result-badge { display: inline-block; border-radius: 999px; padding: .3rem .65rem; font-size: .76rem; font-weight: 700; }
      .badge-healthy { color: #205A32; background: #E7F4E9; }
      .badge-review { color: #79500A; background: #FFF3DC; }
      .guide-illustration {
        display: flex; align-items: center; justify-content: center;
        height: 78px; border-radius: 12px; background: var(--cc-sage); margin-bottom: .9rem;
      }
      .guide-illustration svg { width: 48px; height: 48px; }
      .guide-card h3 { color: var(--cc-dark); font-size: 1.02rem; margin: .35rem 0 .75rem; overflow-wrap: anywhere; }
      .guide-card p { color: var(--cc-muted); font-size: .86rem; line-height: 1.55; }
      .guide-card strong { color: var(--cc-text); }
      .disclaimer {
        background: var(--cc-sage); border-left: 3px solid var(--cc-primary);
        border-radius: 8px; padding: .85rem 1rem; color: var(--cc-dark); font-size: .88rem;
      }
      .stButton > button, .stDownloadButton > button {
        border-radius: 10px; font-weight: 650; min-height: 2.65rem;
        transition: transform .15s ease, box-shadow .15s ease;
      }
      .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-1px); box-shadow: 0 5px 14px rgba(35, 131, 75, .14);
      }
      [data-testid="stFileUploader"] section {
        border: 1px dashed #B8C9B9; border-radius: 14px; background: var(--cc-surface);
      }
      @media (max-width: 760px) {
        [data-testid="stMainBlockContainer"] { padding: 1rem 1rem 1.5rem; }
        .st-key-hero-section { min-height: auto; padding: 1.1rem; border-radius: 15px; }
        .stat-card { height: 94px; padding: .75rem; }
        .stat-value { font-size: 1.55rem; }
        .stat-latest { font-size: .9rem; }
      }
      @media (max-width: 480px) {
        [data-testid="stMainBlockContainer"] { padding: 1rem .75rem 1.5rem; }
        .st-key-hero-section h1 { font-size: 1.5rem; }
        .result-card { padding: 1rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Model dan state sesi
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model YOLOv8 Classification...")
def load_model() -> YOLO:
    """Memuat model sekali dan menggunakan ulang resource pada sesi Streamlit."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}. Letakkan best.pt satu folder dengan app.py."
        )
    return YOLO(str(MODEL_PATH))


def get_model_class_names() -> list[str]:
    """Membaca nama kelas langsung dari checkpoint yang digunakan untuk inferensi."""
    names = load_model().names
    if isinstance(names, dict):
        return [str(name) for _, name in sorted(names.items(), key=lambda item: int(item[0]))]
    return [str(name) for name in names]


def initialize_session() -> None:
    if "navigation_page" not in st.session_state:
        st.session_state.navigation_page = "Beranda"
    if "history" not in st.session_state:
        st.session_state.history = []
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "last_result_source" not in st.session_state:
        st.session_state.last_result_source = None
    if "last_result_image" not in st.session_state:
        st.session_state.last_result_image = None


initialize_session()


def go_to_analysis() -> None:
    st.session_state.navigation_page = "Analisis Gambar"


def go_to_page(page_name: str) -> None:
    st.session_state.navigation_page = page_name


# -----------------------------------------------------------------------------
# Fungsi bantuan
# -----------------------------------------------------------------------------
def read_uploaded_image(uploaded_file) -> Image.Image:
    """Validasi ukuran dan format lalu mengubah gambar menjadi RGB."""
    image_bytes = uploaded_file.getvalue()
    max_bytes = MAX_IMAGE_SIZE_MB * 1024 * 1024
    if len(image_bytes) > max_bytes:
        raise ValueError(f"Ukuran gambar melebihi batas {MAX_IMAGE_SIZE_MB} MB.")

    try:
        with Image.open(BytesIO(image_bytes)) as opened_image:
            opened_image.verify()
        with Image.open(BytesIO(image_bytes)) as opened_image:
            return opened_image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("File tidak dapat dibaca sebagai gambar yang valid.") from exc


def make_thumbnail(image: Image.Image) -> bytes:
    thumbnail = image.copy()
    thumbnail.thumbnail((320, 240))
    output = BytesIO()
    thumbnail.save(output, format="JPEG", quality=76, optimize=True)
    return output.getvalue()


def render_page_heading(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="page-heading">
          <div class="eyebrow">{html.escape(eyebrow)}</div>
          <h1>{html.escape(title)}</h1>
          <p>{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stat_card(
    label: str,
    value: str,
    icon: str,
    value_class: str = "",
) -> None:
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    st.markdown(
        f"""
        <div class="stat-card">
          <div class="stat-top">
            <span class="stat-label">{safe_label}</span>
            <span class="stat-icon" aria-hidden="true">{icon}</span>
          </div>
          <div class="stat-value {html.escape(value_class)}">{safe_value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def run_prediction(image: Image.Image) -> dict:
    """Menjalankan klasifikasi dan mengembalikan hasil yang siap ditampilkan."""
    model = load_model()
    prediction = model.predict(
        source=image,
        imgsz=224,
        device="cpu",
        verbose=False,
    )[0]

    if prediction.probs is None:
        raise RuntimeError(
            "Model tidak menghasilkan probabilitas klasifikasi. "
            "Pastikan best.pt adalah model YOLOv8 Classification."
        )

    probabilities = prediction.probs.data.detach().cpu().tolist()
    ranked = sorted(
        enumerate(probabilities),
        key=lambda item: item[1],
        reverse=True,
    )
    predicted_index = int(prediction.probs.top1)
    predicted_name = prediction.names[predicted_index]
    confidence = float(prediction.probs.top1conf) * 100

    ranked_classes = [
        {
            "Kelas": str(prediction.names[index]),
            "Probabilitas (%)": round(float(score) * 100, 2),
        }
        for index, score in ranked
    ]

    return {
        "timestamp": datetime.now(LOCAL_TIMEZONE).strftime("%d-%m-%Y %H:%M:%S WIB"),
        "class_name": str(predicted_name),
        "confidence": round(confidence, 2),
        "probabilities": ranked_classes,
    }


def render_prediction_result(result: dict) -> None:
    class_name = result["class_name"]
    normalized_name = class_name.casefold().strip()
    if normalized_name == "no disease":
        status, status_class = "Label model · No disease", "badge-healthy"
        condition_note = "Hasil ini bukan kepastian bahwa tanaman bebas penyakit atau gangguan."
    elif normalized_name == "cabbage aphid colony":
        status, status_class = "Label model · Hama", "badge-review"
        condition_note = "Periksa kembali tanaman secara visual dan konfirmasikan sebelum mengambil tindakan."
    else:
        status, status_class = "Label model · Perlu ditinjau", "badge-review"
        condition_note = "Gunakan hasil sebagai petunjuk awal; periksa kondisi kubis secara visual."

    st.markdown(
        f"""
        <div class="result-card">
          <div class="eyebrow">HASIL KLASIFIKASI</div>
          <div class="result-class">{html.escape(class_name)}</div>
          <span class="result-badge {status_class}">{html.escape(status)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.metric("Confidence model", f"{result['confidence']:.2f}%")
    st.caption(condition_note)
    st.caption(
        "Confidence menunjukkan tingkat keyakinan relatif model terhadap kelas yang dipilih, "
        "bukan kepastian diagnosis di lapangan."
    )

    st.markdown("#### Probabilitas setiap kelas")
    st.bar_chart(
        {
            "Kelas": [item["Kelas"] for item in result["probabilities"]],
            "Probabilitas (%)": [
                item["Probabilitas (%)"] for item in result["probabilities"]
            ],
        },
        x="Probabilitas (%)",
        y="Kelas",
        horizontal=True,
    )


def build_history_csv(history: list[dict]) -> str:
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(["Waktu", "Kelas Prediksi", "Confidence (%)"])
    for item in history:
        writer.writerow([item["timestamp"], item["class_name"], item["confidence"]])
    return output.getvalue()


# -----------------------------------------------------------------------------
# Navigasi
# -----------------------------------------------------------------------------
PAGES = ["Beranda", "Analisis Gambar", "Panduan Kelas", "Riwayat", "Tentang"]
NAVIGATION_ICONS = {
    "Beranda": ":material/home:",
    "Analisis Gambar": ":material/image_search:",
    "Panduan Kelas": ":material/menu_book:",
    "Riwayat": ":material/history:",
    "Tentang": ":material/info:",
}

with st.sidebar:
    st.markdown(
        """
        <div>
          <span class="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 48 48" fill="none">
              <path d="M39 8C22 8 10 14 10 27c0 7 5 12 12 12C35 39 40 25 39 8Z" fill="#23834B"/>
              <path d="M11 38c6-9 13-15 24-23" stroke="#EAF2E9" stroke-width="2.5" stroke-linecap="round"/>
            </svg>
          </span>
          <span class="brand-name">CabbageCare</span>
        </div>
        <div class="brand-description">
          Asisten klasifikasi kondisi kubis berbasis computer vision.
        </div>
        <div class="nav-label">Navigasi</div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(key="navigation-menu"):
        for page_name in PAGES:
            st.button(
                page_name,
                key=f"nav-{page_name}",
                icon=NAVIGATION_ICONS[page_name],
                type=(
                    "primary"
                    if st.session_state.navigation_page == page_name
                    else "tertiary"
                ),
                on_click=go_to_page,
                args=(page_name,),
                width="stretch",
            )
    st.markdown(
        '<div class="brand-description">Analisis gambar sebagai pemeriksaan awal, bukan diagnosis.</div>',
        unsafe_allow_html=True,
    )

page = st.session_state.navigation_page


# -----------------------------------------------------------------------------
# Halaman Beranda
# -----------------------------------------------------------------------------
if page == "Beranda":
    with st.container(key="hero-section"):
        hero_text, hero_action = st.columns([4, 1.75], gap="medium", vertical_alignment="center")
        with hero_text:
            st.markdown(
                """
                <div class="hero-eyebrow">CABBAGE HEALTH ASSISTANT</div>
                <h1>Kenali Kondisi Kubis dengan Teknologi AI</h1>
                <p>Unggah foto kubis untuk melihat prediksi kelas dan probabilitas dari YOLOv8.</p>
                """,
                unsafe_allow_html=True,
            )
        with hero_action:
            st.button(
                "Mulai Analisis",
                type="primary",
                on_click=go_to_analysis,
                width="stretch",
            )

    history = st.session_state.history
    latest_class = history[-1]["class_name"] if history else "Belum ada"
    stat_columns = st.columns(3, gap="medium")
    with stat_columns[0]:
        render_stat_card("Total pemeriksaan", str(len(history)), "▦", "stat-number")
    with stat_columns[1]:
        render_stat_card(
            "Kelas ditemukan",
            str(len({item["class_name"] for item in history})),
            "◉",
            "stat-number",
        )
    with stat_columns[2]:
        render_stat_card("Prediksi terakhir", latest_class, "↗", "stat-latest")

    st.markdown("### Akses cepat")
    quick_access = [
        ("Analisis Gambar", "Unggah foto untuk klasifikasi.", "analysis"),
        ("Panduan Kelas", "Lihat label dalam model.", "guide"),
        ("Riwayat", "Tinjau hasil pemeriksaan.", "history"),
    ]
    quick_columns = st.columns(3, gap="medium")
    for column, (target_page, description, card_id) in zip(quick_columns, quick_access):
        with column:
            with st.container(key=f"quick-card-{card_id}"):
                st.markdown(
                    f'<div class="feature-card"><h3>{html.escape(target_page)}</h3>'
                    f"<p>{html.escape(description)}</p></div>",
                    unsafe_allow_html=True,
                )
                st.button(
                    {
                        "Analisis Gambar": "Buka",
                        "Panduan Kelas": "Buka",
                        "Riwayat": "Buka",
                    }[target_page],
                    icon=NAVIGATION_ICONS[target_page],
                    key=f"quick-{target_page}",
                    on_click=go_to_page,
                    args=(target_page,),
                    width="stretch",
                )

    if history:
        st.markdown("### Pemeriksaan terbaru")
        st.dataframe(
            [
                {
                    "Waktu": item["timestamp"],
                    "Hasil": item["class_name"],
                    "Confidence": f"{item['confidence']:.2f}%",
                }
                for item in reversed(history[-5:])
            ],
            hide_index=True,
            width="stretch",
        )


# -----------------------------------------------------------------------------
# Halaman Analisis Gambar
# -----------------------------------------------------------------------------
elif page == "Analisis Gambar":
    render_page_heading(
        "ANALISIS",
        "Analisis gambar",
        "Pilih foto dari perangkat atau ambil gambar dengan kamera untuk memulai klasifikasi.",
    )

    input_method = st.radio(
        "Sumber gambar",
        ["Upload gambar", "Ambil dari kamera"],
        horizontal=True,
    )
    if input_method == "Upload gambar":
        uploaded_file = st.file_uploader(
            "Pilih gambar kubis",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            help=f"Format JPG, JPEG, PNG, WEBP, BMP. Maksimal {MAX_IMAGE_SIZE_MB} MB.",
            max_upload_size=MAX_IMAGE_SIZE_MB,
        )
    else:
        uploaded_file = st.camera_input("Ambil foto kubis")

    if uploaded_file is not None:
        image_fingerprint = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
        try:
            image = read_uploaded_image(uploaded_file)
            has_matching_result = (
                st.session_state.last_result is not None
                and st.session_state.last_result_source == image_fingerprint
            )
            preview_column, result_column = st.columns([1.05, 0.95], gap="large")
            with preview_column:
                st.image(image, caption="Preview gambar", width="stretch")
                st.caption("Pastikan kubis terlihat cukup jelas di dalam gambar.")
            with result_column:
                if has_matching_result:
                    render_prediction_result(st.session_state.last_result)
                    button_label = "Periksa ulang gambar"
                else:
                    st.markdown("### Siap dianalisis")
                    st.write("Gambar akan diproses oleh model klasifikasi yang tersedia.")
                    button_label = "Mulai klasifikasi"

                if st.button(button_label, type="primary", width="stretch"):
                    try:
                        with st.spinner("Model sedang menganalisis gambar..."):
                            prediction_result = run_prediction(image)
                        prediction_result["thumbnail"] = make_thumbnail(image)
                        st.session_state.last_result = prediction_result
                        st.session_state.last_result_source = image_fingerprint
                        st.session_state.last_result_image = image.copy()
                        st.session_state.history.append(prediction_result)
                        st.rerun()
                    except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as exc:
                        st.error(f"Prediksi gagal dijalankan: {exc}")
        except ValueError as exc:
            st.error(str(exc))
    elif st.session_state.last_result is not None:
        st.info("Hasil pemeriksaan terakhir tetap tersedia selama sesi ini.")
        preview_column, result_column = st.columns([1.05, 0.95], gap="large")
        with preview_column:
            if st.session_state.last_result_image is not None:
                st.image(
                    st.session_state.last_result_image,
                    caption="Gambar pemeriksaan terakhir",
                    width="stretch",
                )
        with result_column:
            render_prediction_result(st.session_state.last_result)
            if st.session_state.last_result_image is not None and st.button(
                "Periksa ulang gambar",
                type="primary",
                width="stretch",
            ):
                try:
                    with st.spinner("Model sedang menganalisis gambar..."):
                        prediction_result = run_prediction(st.session_state.last_result_image)
                    prediction_result["thumbnail"] = make_thumbnail(
                        st.session_state.last_result_image
                    )
                    st.session_state.last_result = prediction_result
                    st.session_state.history.append(prediction_result)
                    st.rerun()
                except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as exc:
                    st.error(f"Prediksi gagal dijalankan: {exc}")
    else:
        st.markdown(
            '<div class="disclaimer">Belum ada gambar. Upload foto atau aktifkan kamera untuk memulai.</div>',
            unsafe_allow_html=True,
        )


# -----------------------------------------------------------------------------
# Halaman Panduan Kelas
# -----------------------------------------------------------------------------
elif page == "Panduan Kelas":
    render_page_heading(
        "REFERENSI MODEL",
        "Panduan kelas",
        "Daftar label dibaca dari checkpoint aktif. Nama kelas adalah keluaran model, bukan diagnosis agronomis.",
    )
    class_names = get_model_class_names()
    leaf_illustration = (
        '<div class="guide-illustration" aria-hidden="true"><svg viewBox="0 0 48 48" fill="none">'
        '<path d="M39 8C22 8 10 14 10 27c0 7 5 12 12 12C35 39 40 25 39 8Z" fill="#23834B"/>'
        '<path d="M11 38c6-9 13-15 24-23" stroke="#EAF2E9" stroke-width="2.5" stroke-linecap="round"/>'
        "</svg></div>"
    )
    guide_columns = st.columns(2, gap="medium")
    for index, class_name in enumerate(class_names):
        with guide_columns[index % 2]:
            with st.container(border=True):
                st.markdown(
                    dedent(
                        f"""
                        <div class="guide-card">
                          {leaf_illustration}
                          <div class="eyebrow">LABEL MODEL {index + 1:02d}</div>
                          <h3>{html.escape(class_name)}</h3>
                          <p><strong>Ciri yang dapat dipastikan</strong><br>
                          Checkpoint menyediakan nama label ini, tetapi tidak menyertakan panduan gejala yang tervalidasi.</p>
                          <p><strong>Pencegahan &amp; penanganan</strong><br>
                          Checkpoint tidak menyertakan panduan pengendalian tervalidasi. Catat foto dan kondisi tanaman, lalu konsultasikan kepada penyuluh atau ahli pertanian setempat sebelum melakukan tindakan.</p>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

    st.markdown(
        '<div class="disclaimer">Model mengenali delapan label pada checkpoint ini. '
        'Untuk informasi gejala dan pengendalian yang spesifik, rujuk sumber penyuluhan pertanian tepercaya. '
        'Aplikasi tidak memberikan rekomendasi pestisida atau diagnosis.</div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Halaman Riwayat
# -----------------------------------------------------------------------------
elif page == "Riwayat":
    render_page_heading(
        "AKTIVITAS",
        "Riwayat pemeriksaan",
        "Tinjau hasil klasifikasi yang tersimpan pada sesi aplikasi saat ini.",
    )
    history = st.session_state.history

    if not history:
        with st.container(border=True):
            st.markdown("### Belum ada pemeriksaan")
            st.write("Hasil klasifikasi yang sudah dijalankan akan muncul di halaman ini.")
            st.button(
                "Mulai analisis",
                type="primary",
                on_click=go_to_analysis,
            )
    else:
        st.metric("Total pemeriksaan sesi ini", len(history))
        available_classes = get_model_class_names()
        filter_options = ["Semua kelas"] + available_classes
        selected_class = st.selectbox("Filter berdasarkan kelas", filter_options)
        filtered_history = [
            item
            for item in reversed(history)
            if selected_class == "Semua kelas" or item["class_name"] == selected_class
        ]

        if filtered_history:
            rows = [
                {
                    "Gambar": (
                        "data:image/jpeg;base64,"
                        + base64.b64encode(item["thumbnail"]).decode("ascii")
                        if item.get("thumbnail")
                        else ""
                    ),
                    "Kelas prediksi": item["class_name"],
                    "Confidence": f"{item['confidence']:.2f}%",
                    "Waktu pemeriksaan": item["timestamp"],
                }
                for item in filtered_history
            ]
            st.dataframe(
                rows,
                column_config={
                    "Gambar": st.column_config.ImageColumn("Gambar", width="small"),
                },
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("Tidak ada pemeriksaan untuk kelas yang dipilih.")

        st.download_button(
            "Export CSV",
            data=build_history_csv(filtered_history),
            file_name="riwayat_klasifikasi_kubis.csv",
            mime="text/csv",
            width="stretch",
        )
        if st.button("Hapus riwayat sesi", type="secondary"):
            st.session_state.history = []
            st.session_state.last_result = None
            st.session_state.last_result_source = None
            st.session_state.last_result_image = None
            st.rerun()

    st.caption(
        "Riwayat disimpan di session_state selama sesi aplikasi aktif dan tidak disimpan permanen."
    )


# -----------------------------------------------------------------------------
# Halaman Tentang
# -----------------------------------------------------------------------------
elif page == "Tentang":
    render_page_heading(
        "INFORMASI",
        "Tentang CabbageCare",
        "Asisten klasifikasi kondisi kubis yang membantu membaca hasil model computer vision.",
    )
    class_names = get_model_class_names()
    about_column, model_column = st.columns([1.15, 0.85], gap="large")
    with about_column:
        with st.container(border=True):
            st.markdown("### Tujuan pengembangan")
            st.write(
                "CabbageCare membantu pengguna mengirim foto kubis dan melihat label "
                "serta probabilitas dari model sebagai pemeriksaan awal."
            )
            st.markdown("### Teknologi")
            st.write("Python · Streamlit · Ultralytics YOLOv8 · Pillow")
            st.markdown("### Cara kerja YOLOv8 Classification")
            st.write(
                "Model menilai satu gambar dan menghasilkan skor untuk setiap kelas, "
                "lalu aplikasi menampilkan kelas dengan skor tertinggi. Model ini melakukan "
                "klasifikasi gambar, bukan object detection, sehingga tidak menghasilkan bounding box."
            )
    with model_column:
        with st.container(border=True):
            st.markdown("### Kelas pada model")
            st.caption(
                f"{len(class_names)} label aktual dibaca dari file best.pt."
            )
            for class_name in class_names:
                st.markdown(f"- {class_name}")
            st.caption(
                "Confidence adalah skor relatif model, bukan jaminan kebenaran prediksi."
            )

st.divider()
st.caption("CabbageCare · Computer Vision · YOLOv8 Classification")
