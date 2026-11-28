import numpy as np
import cv2
from pathlib import Path
import torch
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2
from torch.utils.data import Dataset, DataLoader, default_collate
from sklearn.metrics import confusion_matrix

from model import CNNframe, ModelGerakan

root = Path(r"D:\KTH-project\dataset")
video_paths = sorted(root.rglob("*.avi"))

train_idx = []
val_idx = []
test_idx = []

peserta_val = {1, 4, 19, 20, 21, 23, 24, 25}
peserta_test = {2, 3, 5, 6, 7, 8, 9, 10, 22}

for i, path in enumerate(video_paths):
    id_peserta = path.stem.split("_")[0]
    nomor_peserta = int(id_peserta.removeprefix("person"))
    
    if 11 <= nomor_peserta <= 18:
        train_idx.append(i)
    elif nomor_peserta in peserta_val:
        val_idx.append(i)
    elif nomor_peserta in peserta_test:
        test_idx.append(i)
        
video = video_paths[train_idx[0]]
nama_anotasi = video.stem.removesuffix("_uncomp")

file_anotasi = root / "00sequences.txt"
baris_anotasi = file_anotasi.read_text(encoding="utf-8-sig").splitlines()

anotasi = {}

for baris in baris_anotasi:
    bagian = baris.split(maxsplit=2)
    
    if len(bagian) == 3 and bagian[1] == "frames":
        nama_video = bagian[0]
        teks_semua_rentang = bagian[2]
        
        daftar_rentang = []
        
        for teks_rentang in teks_semua_rentang.split(","):
            awal, akhir = teks_rentang.strip().split("-")
            daftar_rentang.append((int(awal), int(akhir)))
            
        anotasi[nama_video] = daftar_rentang

sebaran_per_klip = []

for baris in baris_anotasi:
    bagian = baris.split()
    
    if bagian and bagian[0] == nama_anotasi:
        for teks_rentang in bagian[2:]:
            rentang_bersih = teks_rentang.rstrip(",")
            rentang_split = rentang_bersih.rsplit("-") 
            awal  = int(rentang_split[0])
            akhir = int(rentang_split[1])
        
            sebaran = np.linspace(awal, akhir, num=12, dtype=int)
            
            sebaran_per_klip.append(sebaran)
        break
    
def ambil_klip(video, sebaran):
    akhir = int(sebaran[-1])
    cap = cv2.VideoCapture(str(video))
    frame_terpilih = []

    for nomor in range(1, akhir+1):
        berhasil, frame = cap.read()
        if not berhasil:
            break
        if nomor in sebaran:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_terpilih.append(frame_rgb)
        
    cap.release()
    
    if len(frame_terpilih) != len(sebaran):
        print(
            f"Lewati {video.name}, frame {sebaran[0]}–{sebaran[-1]} "
            f"({len(frame_terpilih)}/{len(sebaran)} terbaca)"
        )
        
        return None

    klip = np.stack(frame_terpilih)
    tensor_klip = (torch.from_numpy(klip).permute(0, 3, 1, 2).float()) / 255.0
    
    return tensor_klip

class DatasetGerakan(Dataset):
    def __init__(self, sampel, augmentasi=False):
        self.sampel = sampel
        self.augmentasi = augmentasi
        
    def __len__(self):
        return len(self.sampel)
    
    def __getitem__(self, idx):
        path, awal, akhir, id_label = self.sampel[idx]
        sebaran = np.linspace(awal, akhir, num=12, dtype=int)
        klip = ambil_klip(path, sebaran)
        
        if klip is not None and self.augmentasi and torch.rand(()).item() < 0.5:
            klip = torch.flip(klip, dims=(-1,))
        
        return klip, id_label

klip_video = []

for sebaran in sebaran_per_klip:
    klip = ambil_klip(video, sebaran)
    klip_video.append(klip)
    
batch_klip = torch.stack(klip_video)
tensor_klip = ambil_klip(video, sebaran_per_klip[1])

torch.manual_seed(42)
model = ModelGerakan()

label_ke_id = {
    "walking": 0,
    "handwaving": 1,
    "handclapping": 2,
    "boxing": 3,
}

def buat_sampel(indeks_video):
    sampel = []
    
    for i in indeks_video:
        path = video_paths[i]
        nama_video = path.stem.removesuffix("_uncomp")
        gerakan = path.relative_to(root).parts[0]
        id_label = label_ke_id[gerakan]
            
        for awal, akhir in anotasi.get(nama_video, []):
            sampel.append((path, awal, akhir, id_label))
            
    return sampel

sample_train = buat_sampel(train_idx)
sample_val = buat_sampel(val_idx)

dataset_train = DatasetGerakan(sample_train, augmentasi=True)
loader_train = DataLoader(dataset_train, batch_size=4, shuffle=True)
klip_uji, label_uji = next(iter(loader_train))

def gabungan_batch_val(batch):
    klip_lengkap = [item for item in batch if item[0] is not None]
    if klip_lengkap:
        return default_collate(klip_lengkap)
    return None

dataset_val = DatasetGerakan(sample_val, augmentasi=False)
loader_val = DataLoader(dataset_val, batch_size=4, shuffle=False, collate_fn=gabungan_batch_val)

gerakan = video.relative_to(root).parts[0]
target = torch.full(
    (batch_klip.shape[0],),
    label_ke_id[gerakan],
    dtype=torch.long,
)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = torch.nn.CrossEntropyLoss()

jumlah_epoch = 20
akurasi_terbaik = -1.0
path = Path(__file__).resolve().parent / "model_kth.pt"

for epoch in range(1, jumlah_epoch + 1):
    print(f"Epoch {epoch}/{jumlah_epoch}")
    model.train()
    total_loss = 0.0

    for langkah, (klip_batch, label_batch) in enumerate(loader_train, start=1):
        optimizer.zero_grad()
        skor = model(klip_batch)
        loss = loss_fn(skor, label_batch)

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * label_batch.size(0)
        
        if langkah % 20 == 0 or langkah == len(loader_train):
            print(f"Batch {langkah}/{len(loader_train)} | Loss: {loss.item():.4f}")
            
    print(f"Rata-rata loss epoch: {total_loss / len(dataset_train):.4f}")

    model.eval()
    total_loss_val = 0.0
    jumlah_benar = 0
    total_klip_val = 0

    with torch.no_grad():
        for batch in loader_val:
            if batch is None:
                continue

            klip_val, label_val = batch
            skor_val = model(klip_val)
            loss_val = loss_fn(skor_val, label_val)

            jumlah_klip = label_val.size(0)
            total_loss_val += loss_val.item() * jumlah_klip
            total_klip_val += jumlah_klip
            jumlah_benar += (skor_val.argmax(dim=1) == label_val).sum().item()

    print(f"Klip yang dievaluasi: {total_klip_val}")
    print(f"Klip yang dilewati: {len(dataset_val) - total_klip_val}")

    if total_klip_val == 0:
        raise RuntimeError("Tidak ada klip validasi yang terbaca lengkap.")

    print(f"Rata-rata loss validasi: {total_loss_val / total_klip_val:.4f}")
    print(f"Akurasi validasi: {jumlah_benar / total_klip_val:.1%}")
    
    akurasi_val = jumlah_benar / total_klip_val

    if akurasi_val > akurasi_terbaik:
        akurasi_terbaik = akurasi_val
        torch.save(model.state_dict(), path)
        print(f"Model terbaik disimpan dari epoch {epoch}")
        
sample_test = buat_sampel(test_idx)
dataset_test = DatasetGerakan(sample_test)
loader_test = DataLoader(
    dataset_test, batch_size=4, shuffle=True, collate_fn=gabungan_batch_val 
)

bobot = torch.load(path,  map_location="cpu", weights_only=True)
model.load_state_dict(bobot)
model.eval()

semua_label = []
semua_prediksi = []

jumlah_benar_test = 0
total_klip_test = 0

with torch.no_grad():
    for batch in loader_test:
        if batch is None:
            continue

        klip_val, label_val = batch
        prediksi_val = model(klip_val).argmax(dim=1)
        semua_label.extend(label_val.tolist())
        semua_prediksi.extend(prediksi_val.tolist())

matriks_test = confusion_matrix(semua_label, semua_prediksi, labels=[0, 1, 2, 3])
print(matriks_test)
print(f"Klip tes: {len(semua_label)}/{len(dataset_test)}")
print(f"Akurasi tes: {matriks_test.trace() / matriks_test.sum():.1%}")
print(f"Handwaving benar: {matriks_test[1, 1] / matriks_test[1].sum():.1%}")