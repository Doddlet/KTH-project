import time
from pathlib import Path

import cv2
import numpy as np
import torch
from playsound3 import playsound

from model import ModelGerakan


def ambil_klip_webcam(kamera):
    frame_terpilih = []
    waktu_berikutnya = time.monotonic()

    while len(frame_terpilih) < 12:
        berhasil, frame = kamera.read()
        if not berhasil:
            return None

        cv2.imshow("Webcam KTH", frame)
        cv2.waitKey(1)
        sekarang = time.monotonic()
        if sekarang >= waktu_berikutnya:
            frame_kecil = cv2.resize(frame, (160, 120))
            frame_rgb = cv2.cvtColor(frame_kecil, cv2.COLOR_BGR2RGB)
            frame_terpilih.append(frame_rgb)
            waktu_berikutnya = sekarang + 0.25

    return frame_terpilih

folder_proyek = Path(__file__).resolve().parent
model = ModelGerakan()
bobot = torch.load(
    folder_proyek / "model_kth.pt",
    map_location="cpu",
    weights_only=True,
)
model.load_state_dict(bobot)
model.eval()

id_ke_label = ["walking", "handwaving", "handclapping", "boxing"]

audio_per_label = {
    "walking": "berjalan.mp3",
    "handwaving": "lambaikan_tangan.mp3",
    "handclapping": "tepuk_tangan.mp3",
    "boxing": "meninju.mp3",
}

kamera = cv2.VideoCapture(0)
label_terakhir = None
suara = None

try:
    while True:
        frame_terpilih = ambil_klip_webcam(kamera)
        if frame_terpilih is None:
            print("Kamera gagal membaca klip")
            break
        
        klip = np.stack(frame_terpilih)
        tensor_klip = torch.from_numpy(klip).permute(0, 3, 1, 2).float() / 255.0
        skor_gerak = (tensor_klip[1:] - tensor_klip[:-1]).abs().mean().item()
        ambang_gerak = 0.0

        if skor_gerak < ambang_gerak:
            print(f"Gerak {skor_gerak:.4f} | Klip dilewati")
            label_terakhir = None
            continue

        masukan = tensor_klip.unsqueeze(0)

        with torch.no_grad():
            id_prediksi = model(masukan).argmax(dim=1).item()

        label_prediksi = id_ke_label[id_prediksi]
        print(f"Gerak {skor_gerak:.4f} | Prediksi {label_prediksi}")
        suara_aktif = suara is not None and suara.is_alive()
        
        if label_prediksi != label_terakhir and not suara_aktif:
            path_audio = folder_proyek / "audio" / audio_per_label[label_prediksi]
            suara = playsound(path_audio, block=False, backend="winmm")
            label_terakhir = label_prediksi
            
except KeyboardInterrupt:
    pass
finally:
    kamera.release()
    if suara is not None and suara.is_alive():
        suara.stop()