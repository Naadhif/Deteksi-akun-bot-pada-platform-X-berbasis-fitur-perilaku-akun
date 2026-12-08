<div align="center">

<img src="docs/assets/banner.svg" alt="BotScope - deteksi akun bot platform X" width="100%">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-JST_dari_nol-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-baseline-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/status-eksperimen_akademik-yellow)

[Tentang](#-tentang-sistem) · [Cara Menjalankan](#-cara-menjalankan) · [Cara Kerja](#-cara-kerja) · [Hasil](#-hasil-eksperimen) · [Struktur](#-struktur-proyek)

</div>

---

## 🔍 Tentang Sistem

**BotScope** adalah website yang memperkirakan apakah sebuah akun di platform X termasuk **bot** atau **manusia**, berdasarkan angka perilaku akunnya. Isi tweet tidak dianalisis.

Proyek ini merupakan implementasi pendamping artikel *"Deteksi akun bot pada platform X menggunakan jaringan saraf tiruan dengan algoritma backpropagation berbasis fitur perilaku akun"*. Jaringan sarafnya ditulis langsung dengan NumPy, termasuk proses backpropagation.

| Fitur | Keterangan |
|---|---|
| 🧍 **Prediksi satu akun** | Isi jumlah retweet, mention, follower, dan status verified |
| 📂 **Prediksi batch** | Unggah CSV (maksimal 32 MB), lalu unduh hasilnya |
| 📊 **Dashboard evaluasi** | Metrik, confusion matrix, dan perbandingan tiga model |

> [!WARNING]
> Pada dataset yang disertakan, akurasi model sekitar **50%**, setara tebakan acak. Gunakan sistem ini untuk pembelajaran dan eksperimen, **bukan** untuk menuduh akun tertentu sebagai bot. Penjelasannya ada di [Hasil Eksperimen](#-hasil-eksperimen).

## 🖥️ Tampilan

![Dashboard BotScope](docs/assets/dashboard.png)

<details>
<summary><b>Lihat halaman hasil prediksi satu akun</b></summary>

![Hasil prediksi](docs/assets/prediksi.png)
</details>

<details>
<summary><b>Lihat halaman hasil prediksi batch (contoh 200 akun)</b></summary>

![Hasil batch](docs/assets/batch.png)
</details>

## 🚀 Cara Menjalankan

**Yang dibutuhkan:** Python 3.10 atau lebih baru, Git (opsional), dan internet untuk memasang pustaka. Model sudah terlatih, jadi **tidak perlu training** terlebih dahulu.

### 1. Unduh proyek

```bash
git clone https://github.com/Naadhif/Deteksi-akun-bot-pada-platform-X-berbasis-fitur-perilaku-akun.git
cd Deteksi-akun-bot-pada-platform-X-berbasis-fitur-perilaku-akun
```

Tanpa Git: klik **Code → Download ZIP**, ekstrak, lalu buka terminal di folder hasil ekstrak.

### 2. Pasang dan jalankan

**Windows, cara cepat:** klik dua kali `run_website.bat`. Skrip ini membuat virtual environment, memasang pustaka, lalu menjalankan website.

**Windows, cara manual** (Command Prompt):

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

### 3. Buka di browser

👉 **http://127.0.0.1:5000**

Untuk menghentikan server, tekan `Ctrl + C` di terminal.

## 🎮 Cara Menggunakan

**Prediksi satu akun:** buka menu **Prediksi**, isi data (misalnya retweet `85`, mention `3`, follower `1200`), lalu klik **Klasifikasikan akun**.

**Prediksi batch:** buka menu **Uji Dataset**, pilih file CSV, lalu klik **Proses seluruh akun**.

```csv
Retweet Count,Mention Count,Follower Count,Verified,Bot Label
85,1,2353,False,1
55,5,9617,True,0
```

| Kolom | Wajib? | Isi |
|---|---|---|
| `Retweet Count` | Ya | Angka, tidak negatif |
| `Mention Count` | Ya | Angka, tidak negatif |
| `Follower Count` | Ya | Angka, tidak negatif |
| `Verified` | Ya | `True`/`False` atau `1`/`0` |
| `Bot Label` | Hanya untuk training dan evaluasi | `1` = bot, `0` = manusia |

Hasil unduhan mendapat tiga kolom tambahan: `Probability_Bot`, `Prediction_Label`, dan `Prediction_Code`.

## ⚙️ Cara Kerja

```mermaid
flowchart LR
    A[/Data akun/] --> B[Isi nilai kosong]
    B --> C[Hitung 4 fitur]
    C --> D[Min-Max Scaling]
    D --> E[Jaringan saraf]
    E --> F{P bot >= threshold?}
    F -- Ya --> G([🤖 Bot])
    F -- Tidak --> H([🧑 Manusia])
```

### Empat fitur perilaku

| Fitur | Rumus |
|---|---|
| Rasio retweet | `Rrt = Retweet / (Follower + 1)` |
| Densitas mention | `Dm = Mention / (Follower + 1)` |
| Skor aktivitas | `As = (Rrt + Dm + Verified) / 3` |
| Status verifikasi | `Verified = 1 atau 0` |

### Arsitektur model

![Arsitektur 4-32-16-1](docs/assets/arsitektur.svg)

| Parameter | Nilai |
|---|---|
| Loss | Binary Cross-Entropy |
| Optimizer | Adam, learning rate 0,001 |
| Batch size | 256 |
| Epoch | Maksimal 120, early stopping (patience 15) |
| Pembagian data | Stratified 70/15/15 (35.000 / 7.500 / 7.500) |
| Threshold | ± 0,498, dipilih dengan Youden J pada data validasi |

Parameter imputasi dan scaling hanya dipelajari dari data latih.

## 📊 Hasil Eksperimen

Dataset: 50.000 akun (25.018 bot dan 24.982 manusia).

![Grafik perbandingan model](docs/assets/performa.svg)

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|--:|--:|--:|--:|--:|--:|
| **Backpropagation ANN** | 0,5036 | 0,5035 | 0,5785 | 0,5384 | 0,5022 | 0,5057 |
| Logistic Regression | 0,5049 | 0,5042 | 0,6454 | 0,5661 | 0,4971 | 0,5033 |
| Random Forest | 0,4967 | 0,4960 | 0,3618 | 0,4184 | 0,5009 | 0,4970 |

**Confusion matrix (Backpropagation ANN)**

| | Prediksi bot | Prediksi manusia |
|---|--:|--:|
| **Aktual bot** | 2.171 | 1.582 |
| **Aktual manusia** | 2.141 | 1.606 |

### Mengapa hasilnya mendekati acak?

Rata-rata fitur mentah kedua kelas hampir sama:

| Rata-rata | Manusia | Bot |
|---|--:|--:|
| Retweet Count | 49,97 | 50,04 |
| Mention Count | 2,53 | 2,50 |
| Follower Count | 4.985 | 4.992 |
| Proporsi Verified | 0,501 | 0,499 |

Ketiga model sama-sama berada di sekitar 0,5. Ini menunjukkan bahwa fitur yang dipakai belum membawa sinyal yang cukup untuk membedakan bot dan manusia pada dataset ini.

**Ide pengembangan:** gunakan dataset berlabel dari akun nyata, tambahkan fitur temporal (frekuensi dan jam posting), umur akun, rasio following/follower, atau analisis teks. Perubahan tersebut memperluas ruang lingkup artikel.

## 🔁 Melatih Ulang Model

Di Windows, klik dua kali `train_again.bat`, atau jalankan:

```bash
python train_model.py --data "dataset/twitter_bot_detection.csv" --seed 42 --epochs 120
```

> [!NOTE]
> - Perintah ini **menimpa** isi folder `artifacts/`. Cadangkan dulu bila angkanya dipakai di artikel.
> - Metrik baseline dapat sedikit berbeda antar versi pustaka.
> - `perbandingan_model.csv` tidak ikut diperbarui oleh skrip.

## 📁 Struktur Proyek

```text
.
├── app.py               # Website Flask
├── bot_model.py         # Fitur, scaling, dan jaringan saraf (NumPy)
├── train_model.py       # Training dan evaluasi
├── requirements.txt     # Daftar pustaka
├── run_website.bat      # Jalankan website (Windows)
├── train_again.bat      # Latih ulang (Windows)
├── artifacts/           # Model dan hasil evaluasi
├── dataset/             # twitter_bot_detection.csv
├── outputs/             # Hasil prediksi batch
├── templates/           # Halaman HTML
├── static/              # CSS
└── docs/assets/         # Gambar untuk README
```

## 🛠️ Kendala Umum

| Masalah | Solusi |
|---|---|
| `python` tidak dikenali | Pasang Python dan centang **Add Python to PATH** |
| Aktivasi ditolak di PowerShell | Gunakan Command Prompt |
| `ModuleNotFoundError` | Aktifkan venv, lalu `pip install -r requirements.txt` |
| Port 5000 sudah dipakai | Ubah `port=5000` di baris akhir `app.py`, misalnya menjadi `5001` |
| Artefak model belum tersedia | Jalankan `python train_model.py` |
| Kolom wajib tidak ditemukan | Samakan nama kolom CSV persis, termasuk huruf besar dan spasi |

---

<div align="center">

Dibuat untuk keperluan akademik · <b>BotScope</b>

</div>
