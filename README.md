# KTH-project

# KTH-project

Demo pengenalan gerakan dari webcam dengan model CNN–GRU yang dilatih dari awal menggunakan dataset KTH Human Actions. Aplikasi menampilkan pratinjau webcam, mencetak prediksi di terminal, dan memutar audio berbahasa Indonesia sesuai gerakan yang terdeteksi.

| Label model | Gerakan |
| --- | --- |
| `walking` | Berjalan |
| `handwaving` | Melambaikan tangan |
| `handclapping` | Tepuk tangan |
| `boxing` | Meninju |

## Jalankan demo di Windows

Siapkan Python 3.14 dan webcam. Repo sudah menyertakan bobot `model_kth.pt` dan empat file MP3, sehingga demo bisa langsung dijalankan setelah dependensi terpasang.

```powershell
git clone https://github.com/Doddlet/KTH-project.git
cd KTH-project
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision numpy opencv-python scikit-learn playsound3
.\.venv\Scripts\python.exe .\cam.py
```

Lakukan satu gerakan selama sekitar tiga detik dengan tubuh dan tangan terlihat di kamera. Terminal menampilkan satu prediksi per klip yang diproses. Audio diputar ketika label prediksi berbeda dari label terakhir yang sudah dibacakan dan pemutaran sebelumnya telah selesai. Tekan **Ctrl+C** di terminal untuk berhenti.

Nilai awal `ambang_gerak` di `cam.py` adalah `0.0`, sehingga semua klip masuk ke model. Untuk menyaring klip saat diam, ukur skor `Gerak` ketika diam dan ketika melakukan gerakan pelan. Jika rentang skornya terpisah, pilih ambang di antara skor tertinggi saat diam dan skor terendah saat bergerak.

## Cara kerja model

1. OpenCV mengambil 12 frame RGB berukuran 160 × 120 piksel untuk setiap klip. Saat demo, frame diambil dengan jeda sekitar 0,25 detik.
2. Model menambahkan tiga kanal selisih RGB antar-frame ke tiga kanal RGB asli. Kanal selisih pada frame pertama diisi nol.
3. CNN mengekstraksi 512 fitur dari setiap frame. GRU membaca urutan fitur tersebut dan lapisan linear menghasilkan skor untuk empat kelas.

## Latih ulang model

Unduh arsip empat kelas dan `00sequences.txt` dari [situs resmi KTH Human Actions](https://www.csc.kth.se/cvap/actions/). Ekstrak video `.avi` ke dalam folder sesuai kelasnya.

```text
dataset/
├── 00sequences.txt
├── boxing/
├── handclapping/
├── handwaving/
└── walking/
```

Di `train.py`, sesuaikan variabel `root` dengan lokasi folder dataset. Nilai awalnya `D:\KTH-project\dataset`. Jika ingin menyimpan bobot demo yang sekarang, salin `model_kth.pt` sebelum memulai karena skrip memakai nama yang sama untuk checkpoint hasil training.

```powershell
.\.venv\Scripts\python.exe .\train.py
```

Skrip mengambil 12 frame per rentang anotasi dan membagi data berdasarkan peserta. Flip horizontal diterapkan secara acak pada klip training. Model dilatih selama 20 epoch dengan Adam, *learning rate* `0.001`, dan *batch size* `4`. Skrip menyimpan bobot dengan akurasi validasi tertinggi, lalu menampilkan matriks konfusi, akurasi tes, dan persentase klip `handwaving` yang dikenali dengan benar.

## File utama

| File | Fungsi |
| --- | --- |
| [`cam.py`](cam.py) | Pengambilan klip webcam, prediksi, dan pemutaran audio |
| [`model.py`](model.py) | Arsitektur CNN–GRU dan perhitungan selisih antar-frame |
| [`train.py`](train.py) | Pembacaan dataset, training, validasi, dan tes |
| [`model_kth.pt`](model_kth.pt) | Bobot model yang dipakai demo |
| [`audio/`](audio/) | Empat file MP3 untuk keluaran demo |
