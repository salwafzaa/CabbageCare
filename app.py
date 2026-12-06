from pathlib import Path

import streamlit as st
from PIL import Image
from ultralytics import YOLO

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best.pt"

st.set_page_config(
    page_title="Klasifikasi Penyakit Kubis",
    page_icon="🥬",
    layout="centered",
)


@st.cache_resource(show_spinner="Memuat model YOLOv8...")
def load_model():
    """Load the trained YOLOv8 classification model once per app session."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {MODEL_PATH}. "
            "Pastikan best.pt berada satu folder dengan app.py."
        )
    return YOLO(str(MODEL_PATH))


st.title("🥬 Klasifikasi Penyakit Daun Kubis")
st.write(
    "Unggah foto kubis untuk mendapatkan prediksi kelas penyakit "
    "menggunakan model YOLOv8 Classification."
)
st.info(
    "Model ini mengklasifikasikan satu gambar secara keseluruhan. "
    "Model tidak menandai lokasi bercak atau area penyakit dengan bounding box."
)

uploaded_file = st.file_uploader(
    "Pilih gambar kubis",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    help="Gunakan gambar yang jelas dan memiliki pencahayaan cukup.",
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception as exc:
        st.error(f"Gambar tidak dapat dibaca: {exc}")
    else:
        st.image(image, caption="Gambar yang diunggah", use_container_width=True)

        if st.button("Prediksi Penyakit", type="primary", use_container_width=True):
            try:
                model = load_model()
                with st.spinner("Model sedang menganalisis gambar..."):
                    result = model.predict(
                        source=image,
                        imgsz=224,
                        device="cpu",
                        verbose=False,
                    )[0]
                    predicted_index = int(result.probs.top1)

                    predicted_name = result.names[predicted_index]

                    confidence = float(result.probs.top1conf) * 100

                if result.probs is None:
                    st.error(
                        "Model tidak mengembalikan probabilitas klasifikasi. "
                        "Pastikan best.pt merupakan model YOLOv8 Classification."
                    )
                else:
                    probabilities = result.probs.data.detach().cpu().tolist()
                    predicted_index = int(result.probs.top1)
                    predicted_name = result.names[predicted_index]
                    confidence = float(result.probs.top1conf) * 100

                    st.subheader("Hasil Prediksi")
                    st.success(f"Kelas terprediksi: **{predicted_name}**")
                    st.metric("Confidence", f"{confidence:.2f}%")

                    ranked = sorted(
                        enumerate(probabilities),
                        key=lambda item: item[1],
                        reverse=True,
                    )
                    class_names = [result.names[index] for index, _ in ranked]
                    class_scores = [round(score * 100, 2) for _, score in ranked]
                    chart_data = {
                        "Kelas": class_names,
                        "Probabilitas (%)": class_scores,
                    }

                    st.subheader("Probabilitas Setiap Kelas")
                    st.bar_chart(
                        chart_data,
                        x="Kelas",
                        y="Probabilitas (%)",
                    )
                    st.dataframe(
                        [
                            {
                                "Kelas": name,
                                "Probabilitas (%)": f"{score:.2f}%",
                            }
                            for name, score in zip(class_names, class_scores)
                        ],
                        hide_index=True,
                        use_container_width=True,
                    )
                    st.caption(
                        "Confidence merupakan tingkat keyakinan model, bukan "
                        "kepastian diagnosis. Gunakan hasil sebagai informasi awal."
                    )
            except Exception as exc:
                st.error("Prediksi gagal dijalankan.")
                st.exception(exc)
else:
    st.caption("Format gambar yang didukung: JPG, JPEG, PNG, WEBP, dan BMP.")

st.divider()
st.caption("Proyek klasifikasi penyakit kubis — YOLOv8 Classification")
