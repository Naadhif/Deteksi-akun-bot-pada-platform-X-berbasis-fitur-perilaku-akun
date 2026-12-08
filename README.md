# BotScope — Deteksi Akun Bot Platform X

Implementasi pendamping artikel **“Deteksi akun bot pada platform X menggunakan jaringan saraf tiruan dengan algoritma backpropagation berbasis fitur perilaku akun”**.

## Isi proyek

- `train_model.py` — membagi data, melatih JST Backpropagation, melatih baseline Logistic Regression dan Random Forest, lalu menghitung metrik.
- `bot_model.py` — rekayasa empat fitur, normalisasi Min-Max, dan implementasi jaringan feedforward dengan backpropagation eksplisit.
- `app.py` — website Flask untuk prediksi satu akun atau prediksi batch melalui CSV.
- `artifacts/` — model terlatih, parameter prapemrosesan, konfigurasi, serta hasil evaluasi.
- `dataset/twitter_bot_detection.csv` — dataset yang disertakan.

## Persyaratan

Python 3.10 atau lebih baru disarankan.

## Cara menjalankan di Windows

1. Ekstrak folder proyek.
2. Buka Command Prompt/PowerShell pada folder `bot_detection_project`.
3. Buat virtual environment dan aktifkan:

```bash
python -m venv venv
venv\Scripts\activate
```

4. Pasang pustaka:

```bash
pip install -r requirements.txt
```

5. Jalankan website:

```bash
python app.py
```

6. Buka alamat `http://127.0.0.1:5000` di browser.

Model dan artefak evaluasi sudah disertakan. Pelatihan ulang tidak diperlukan untuk menjalankan website.

## Melatih ulang model

Gunakan dataset yang disertakan atau CSV lain yang memiliki kolom wajib:

- `Retweet Count`
- `Mention Count`
- `Follower Count`
- `Verified`
- `Bot Label` (diperlukan untuk pelatihan)

Jalankan:

```bash
python train_model.py
```

Atau tentukan file dan seed:

```bash
python train_model.py --data "dataset/twitter_bot_detection.csv" --seed 42 --epochs 120
```

Perintah tersebut akan memperbarui file di folder `artifacts/`.

## Metode dan rumus fitur

Urutan fitur model adalah `[Rrt, Dm, As, Verified]`.

- `Rrt = Retweet Count / (Follower Count + 1)`
- `Dm = Mention Count / (Follower Count + 1)`
- `As = (Rrt + Dm + Verified) / 3`
- `Verified`: True menjadi 1 dan False menjadi 0.

Pembagian data menggunakan stratified split 70% pelatihan, 15% validasi, dan 15% pengujian. Parameter imputasi dan Min-Max Scaling dipelajari dari subset pelatihan saja. Threshold klasifikasi dipilih dari subset validasi menggunakan Youden J (memaksimalkan TPR − FPR). Subset pengujian digunakan untuk evaluasi akhir.

Arsitektur operasional: 4 input → 32 neuron ReLU → 16 neuron ReLU → 1 output Sigmoid, Binary Cross-Entropy, dan Adam untuk pembaruan gradien melalui backpropagation. Ini merupakan konfigurasi implementasi yang dipilih untuk mengisi parameter yang pada naskah artikel masih dinyatakan akan ditentukan melalui eksperimen.

## Website

- Prediksi satu akun: masukkan jumlah retweet, mention, follower, dan status verified.
- Prediksi batch: unggah CSV dengan empat kolom fitur mentah. Jika tersedia `Bot Label`, sistem juga menghitung metrik pada file itu.
- Hasil batch dapat diunduh sebagai CSV dengan tambahan probabilitas, label prediksi, dan kode prediksi.

## Catatan interpretasi

`Bot Label = 1` diperlakukan sebagai bot dan `Bot Label = 0` sebagai manusia/non-bot. Klasifikasi adalah estimasi model pada data yang diberikan, bukan bukti pasti mengenai identitas atau pengendalian akun. Dataset ini merupakan data tabular dan tidak diperlakukan sebagai urutan waktu.

## Ringkasan hasil eksperimen pada dataset yang disertakan

Dengan seed 42 dan pembagian 35.000/7.500/7.500, hasil subset uji untuk JST Backpropagation adalah accuracy **0,5036**, precision **0,5035**, recall **0,5785**, F1-score **0,5384**, PR-AUC **0,5022**, dan ROC-AUC **0,5057**. Nilai tersebut mendekati kinerja acak. Logistic Regression memperoleh accuracy 0,5049 dan ROC-AUC 0,5033; Random Forest memperoleh accuracy 0,4967 dan ROC-AUC 0,4970.

Artinya, pada dataset ini empat fitur yang ditentukan artikel belum memberikan sinyal yang cukup kuat untuk membedakan bot dan manusia. Jangan menafsirkan prediksi website sebagai hasil deteksi yang sudah andal. Hasil ini justru perlu dilaporkan secara jujur sebagai temuan dan keterbatasan eksperimen. Untuk meningkatkan kemampuan model, diperlukan evaluasi fitur tambahan, tetapi penggunaan fitur lain (misalnya teks Tweet atau informasi temporal) merupakan perluasan metode dan harus ditulis sebagai perubahan dari ruang lingkup artikel saat ini.
