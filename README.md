# Deteksi Kategori Visual Feses Ayam sebagai Alat Bantu Skrining Penyakit Unggas Menggunakan YOLOv8 dan YOLO11

Repository ini berisi implementasi lengkap proyek *Deep Learning* (Kelompok 4) untuk mendeteksi dan melokalisasi empat kategori kondisi visual feses ayam berbasis deteksi objek menggunakan arsitektur **YOLOv8** (`YOLOv8n`) dan **YOLO11** (`YOLO11n`, `YOLO11s`, `YOLO11m`), lengkap dengan *pipeline* pembersihan data bebas kebocoran (*data leakage*), perbandingan penanganan ketidakseimbangan kelas (**Random Oversampling / ROS** vs **Class Weight / CW**), serta layanan REST API menggunakan **FastAPI**.

---

## Kelas Target

| ID Kelas | Label | Keterangan |
| :---: | :--- | :--- |
| 0 | `cocci` | Coccidiosis |
| 1 | `healthy` | Kondisi sehat (normal) |
| 2 | `ncd` | Newcastle Disease |
| 3 | `salmo` | Salmonella |

---

## Struktur Direktori

```text
.
├── api/
│   ├── main.py                                          # Implementasi REST API (FastAPI)
│   ├── YOLOv11s_augmented.pt                            # Bobot model terbaik aktif pada API (YOLO11s ROS, 18,3 MB)
│   └── YOLOv11n_Class Weight.pt                         # Bobot pembanding (YOLO11n Class Weight, 25,4 MB)
├── notebook_projects/
│   ├── [Data_Preparation]_Poultry_Disease_Classification.ipynb  # Pembersihan data, dHash, group-aware split, ROS
│   ├── YOLOv8n_augmentasi.ipynb                         # Pelatihan & evaluasi YOLOv8n (ROS)
│   ├── YOLOv8n_classweight.ipynb                        # Pelatihan & evaluasi YOLOv8n (Class Weight)
│   ├── YOLOv11n_augmentasi.ipynb                        # Pelatihan & evaluasi YOLO11n (ROS)
│   ├── YOLOv11n_classweight.ipynb                       # Pelatihan & evaluasi YOLO11n (Class Weight)
│   ├── YOLOv11s_augmentation.ipynb                      # Pelatihan & evaluasi YOLO11s (ROS - Model Terbaik)
│   ├── YOLOv11s_classweight.ipynb                       # Pelatihan & evaluasi YOLO11s (Class Weight)
│   ├── YOLOv11m_augmentasi.ipynb                        # Pelatihan & evaluasi YOLO11m (ROS)
│   └── YOLOv11m_classweight.ipynb                       # Pelatihan & evaluasi YOLO11m (Class Weight)
├── requirements.txt                                     # Daftar dependensi Python
├── .gitignore
└── README.md
```

---

## Ringkasan Metodologi & Hasil

1. **Pembersihan Data & Anti-Leakage (`[Data_Preparation]_Poultry_Disease_Classification.ipynb`)**:
   - Integrasi data dari Kaggle/Zenodo dan anotasi *bounding box* Roboflow (6.812 citra mentah).
   - Validasi integritas citra & label, deduplikasi eksak berbasis **MD5**, serta deteksi kemiripan visual (*near-duplicate*) menggunakan **dHash** (ambang jarak Hamming ≤ 6).
   - Pembagian dataset **70% train / 15% val / 15% test** menggunakan **Group-Aware Stratified Split** agar citra yang mirip secara visual tidak tersebar lintas *split*.
2. **Penanganan Ketidakseimbangan Kelas**:
   - **Jalur ROS (Random Oversampling)**: Duplikasi sampel kelas minoritas pada *train set* (khususnya `ncd`) agar distribusi latih seimbang.
   - **Jalur CW (Class Weight)**: Pelatihan pada *train set* asli dengan pembobotan kerugian klasifikasi (`cls_pw = 0.5`) dan augmentasi *online*.
3. **Model Terbaik**:
   - **YOLO11s (ROS)** (`api/YOLOv11s_augmented.pt`) dipilih untuk layanan API dengan performa *test set* tertinggi: **mAP@0.5 = 0,872**, **mAP@0.5:0.95 = 0,535**, **Precision = 0,858**, dan **Recall = 0,813**.

---

## Bobot Model

Bobot model utama untuk menjalankan API (**`api/YOLOv11s_augmented.pt`**, ukuran ~18,3 MB) **sudah tersedia langsung di dalam repository ini** sehingga API dapat langsung dijalankan setelah melakukan *clone*.

> **Catatan Google Drive (Opsional):** Apabila seluruh bobot eksperimen (8 model, termasuk varian `YOLO11m`) ingin diunduh secara terpisah, tautan Google Drive dapat ditambahkan di sini:
> - Link Google Drive Bobot Lengkap: `[Tambahkan tautan Google Drive di sini jika diperlukan]`

---

## Instalasi Dependensi

Pastikan **Python 3.10+** sudah terpasang, lalu buat *virtual environment* (opsional namun disarankan) dan pasang seluruh dependensi dari `requirements.txt`:

```bash
git clone https://github.com/Sands225/Poultry-Disease-Classification.git
cd Poultry-Disease-Classification

python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

---

## Cara Menjalankan Pengembangan & Pelatihan Model (Notebook)

Notebook di dalam folder `notebook_projects/` dirancang untuk dijalankan di **Google Colab (GPU T4/L4)** maupun **Jupyter Notebook/Lab** lokal:

1. **Persiapan Dataset**:
   - Buka dan jalankan `notebook_projects/[Data_Preparation]_Poultry_Disease_Classification.ipynb`.
   - Sesuaikan *path* direktori dataset/Google Drive pada sel konfigurasi awal.
   - Jalankan seluruh sel secara berurutan untuk menghasilkan dataset bersih (`train`/`val`/`test`) beserta versi ROS (`data.yaml`).
2. **Pelatihan & Evaluasi Model**:
   - Pilih salah satu notebook pelatihan di `notebook_projects/` (misalnya `YOLOv11s_augmentation.ipynb` untuk model terbaik).
   - Pastikan *path* `data.yaml` mengarah ke hasil tahap *Data Preparation*.
   - Jalankan seluruh sel untuk melatih model, mengevaluasi metrik (*Precision*, *Recall*, *mAP@0.5*, *mAP@0.5:0.95*), dan menyimpan bobot terbaik (`best.pt`).
3. **Integrasi ke API**:
   - Salin bobot hasil pelatihan ke folder `api/` (secara default `api/main.py` memuat `api/YOLOv11s_augmented.pt`).

---

## Cara Menjalankan API (FastAPI)

### Menjalankan Server Lokal

Jalankan perintah berikut dari direktori utama (*root*) proyek:

```bash
uvicorn api.main:app --reload
```

Atau dari dalam direktori `api/`:

```bash
cd api
uvicorn main:app --reload
```

Setelah server aktif, layanan tersedia di:
- **Base URL**: `http://127.0.0.1:8000`
- **Dokumentasi Interaktif (Swagger UI)**: `http://127.0.0.1:8000/docs`

### Daftar Endpoint

#### 1. Cek Status Server
- **Endpoint**: `GET /`
- **Contoh Respons**:
  ```json
  {
    "status": "online",
    "model": "YOLOv11s_augmented.pt",
    "classes": {
      "0": "cocci",
      "1": "healthy",
      "2": "ncd",
      "3": "salmo"
    }
  }
  ```

#### 2. Prediksi Citra Feses Unggas
- **Endpoint**: `POST /predict`
- **Parameter**:
  - `file` (*form-data*, wajib): Berkas gambar feses unggas (`JPG`/`PNG`). Berkas non-gambar akan ditolak dengan status `400 Bad Request`.
  - `conf` (*query*, opsional, default `0.4`, rentang `0.0`–`1.0`): Ambang batas minimum *confidence score*.
- **Contoh Pengujian via `curl`**:
  ```bash
  curl -X POST "http://127.0.0.1:8000/predict?conf=0.4" \
       -F "file=@contoh_feses.jpg"
  ```
- **Contoh Respons (`200 OK`)**:
  ```json
  {
    "status": "success",
    "filename": "contoh_feses.jpg",
    "image_size": {
      "width": 640,
      "height": 480
    },
    "confidence_threshold": 0.4,
    "total_detections": 1,
    "detections": [
      {
        "class_id": 2,
        "class_name": "ncd",
        "confidence": 0.6793,
        "bbox_xyxy": [112.45, 84.12, 340.88, 295.67]
      }
    ]
  }
  ```
