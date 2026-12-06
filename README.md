# Klasifikasi Penyakit Daun Kubis — Streamlit + YOLOv8

Aplikasi ini menggunakan model YOLOv8 Classification hasil training (`best.pt`). Model memprediksi satu kelas untuk satu gambar dan menampilkan confidence serta probabilitas tiap kelas.

## Struktur project

```text
cabbage_streamlit_app/
├── app.py
├── best.pt
├── requirements.txt
├── .gitignore
└── README.md
```

## Menjalankan di Windows dengan VS Code

1. Install Python 3.11 dan VS Code (aktifkan ekstensi Python di VS Code).
2. Buka folder project ini di VS Code.
3. Buka Terminal > New Terminal, lalu jalankan:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Jika PowerShell memblokir aktivasi environment, jalankan perintah ini pada terminal yang sama, lalu aktifkan ulang environment:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Deploy ke Streamlit Community Cloud

1. Upload seluruh file project (termasuk `best.pt`) ke repository GitHub.
2. Buka https://share.streamlit.io dan masuk menggunakan GitHub.
3. Pilih **Create app**, lalu pilih repository dan branch yang berisi project.
4. Isi **Main file path** dengan `app.py`, kemudian pilih **Deploy**.
5. Setelah proses build selesai, buka URL aplikasi yang diberikan Streamlit.

Catatan: model dijalankan pada CPU untuk kompatibilitas deployment. Dataset training dan notebook tidak diperlukan oleh aplikasi inference ini.
