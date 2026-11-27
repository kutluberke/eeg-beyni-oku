r"""Beyni oku, 2. adım: kayan pencere olasılıkları.

Ne yapar: oyundaki 3 kişi (7, 33, 5) için EEGNet'i "yeni kişi" kurgusuyla eğitir
(eğitim = diğer 39 kişi, oyundaki kişinin hiçbir verisi eğitimde yok). Model 1 s'lik
parçalarla eğitilir. Oyundaki kişinin her denemesi (0-3 s) 0,5 s adımla kayan 5 pencereyle
okunur, her pencere için "sağ el" olasılığı kaydedilir. Nihai cevap = 5 olasılığın ortalaması.

Kararlar ölçümden önce verildi (notlar/tasarim.md, notlar/tahmin.md); test verisine göre ayar yok.
Veri, önceki projenin indirdiği klasörden yalnızca OKUNUR (../eeg_genelleme/data).
Kaldığı yerden devam eder: biten kişiler CSV'den okunur, tekrar eğitilmez.

Çalıştır:  python -u 01_kayan_pencere.py   (CSV'ler Excel'de açıkken çalıştırma)
"""
import time
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import mne
mne.set_log_level("ERROR")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from moabb.utils import set_download_dir

ROOT = Path(__file__).resolve().parent            # proje klasörü (sabit yol yok)
VERI = ROOT.parent / "eeg_genelleme" / "data"     # önceki projenin indirdiği veri (salt okunur)
assert (VERI / "MNE-eegbci-data").exists(), f"Veri klasörü bulunamadı: {VERI}"
set_download_dir(str(VERI))
from moabb.datasets import PhysionetMI
from moabb.paradigms import MotorImagery

SEED = 42
OYUN_KISILERI = [7, 33, 5]          # kolay, orta, zor
TUM_KISILER = list(range(1, 41))    # önceki projeyle aynı 40 kişi
SF = 128                            # Hz
PENCERE = 1 * SF                    # 1 s = 128 örnek
ADIM = SF // 2                      # 0,5 s
BASLANGICLAR = list(range(0, 3 * SF - PENCERE + 1, ADIM))   # 0, 64, 128, 192, 256 -> 5 pencere
EPOCH = 30                          # sabit; erken durdurma yok
LR, BATCH = 1e-3, 64

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
F_PROB = OUT / "01_olasiliklar.csv"
F_OZET = OUT / "01_ozet.csv"


class EEGNet(nn.Module):            # önceki projedeki EEGNet-8,2 ile aynı mimari
    def __init__(self, n_ch, n_t, n_cls, F1=8, D=2, F2=16, k=64, drop=0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(drop))
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(drop))
        with torch.no_grad():
            n_flat = self.block2(self.block1(torch.zeros(1, 1, n_ch, n_t))).numel()
        self.fc = nn.Linear(n_flat, n_cls)

    def forward(self, x):
        return self.fc(self.block2(self.block1(x)).flatten(1))

    @torch.no_grad()
    def max_norm(self):
        w = self.block1[2].weight
        w.copy_(torch.renorm(w, 2, 0, 1.0))
        self.fc.weight.copy_(torch.renorm(self.fc.weight, 2, 0, 0.25))


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def parcala(X):
    """(deneme, kanal, zaman) -> (deneme, pencere, kanal, 128)"""
    return np.stack([X[:, :, b:b + PENCERE] for b in BASLANGICLAR], axis=1)


def egit(Xtr, ytr):
    set_seed(SEED)
    model = EEGNet(Xtr.shape[1], Xtr.shape[2], 2)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(Xtr).unsqueeze(1), torch.from_numpy(ytr)
    g = torch.Generator().manual_seed(SEED)
    model.train()
    for ep in range(EPOCH):
        perm = torch.randperm(len(yt), generator=g)
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            lossf(model(Xt[idx]), yt[idx]).backward()
            opt.step()
            model.max_norm()
    model.eval()
    return model


# --- veri ---
ds = PhysionetMI(imagined=True)
paradigm = MotorImagery(n_classes=2, events=["left_hand", "right_hand"], resample=SF)
X, y_str, meta = paradigm.get_data(dataset=ds, subjects=TUM_KISILER)
X = (X * 1e6).astype(np.float32)                    # V -> µV
assert X.shape[2] >= 3 * SF, f"Deneme 3 s'den kısa: {X.shape}"
X = X[:, :, :3 * SF]
y_str = np.asarray(y_str, dtype=str)
classes = sorted(set(y_str))                        # ['left_hand', 'right_hand']
assert classes == ["left_hand", "right_hand"], classes
y = np.array([classes.index(c) for c in y_str], dtype=np.int64)
subj = meta["subject"].to_numpy().astype(int)
run = meta["run"].to_numpy().astype(int)
print("Veri:", X.shape, "| pencere başlangıçları (s):", [b / SF for b in BASLANGICLAR], flush=True)

# --- kaldığı yerden devam ---
probs = pd.read_csv(F_PROB).to_dict("records") if F_PROB.exists() else []
ozet = pd.read_csv(F_OZET).to_dict("records") if F_OZET.exists() else []
done = {int(r["subject"]) for r in ozet}
if done:
    print("Daha önce biten kişiler atlanıyor:", sorted(done), flush=True)

for s in OYUN_KISILERI:
    if s in done:
        continue
    t0 = time.time()
    own, train = subj == s, subj != s
    assert not (own & train).any()                  # sızıntı kontrolü

    P = parcala(X[train])                           # eğitim: her denemeden 5 parça
    Xtr = P.reshape(-1, P.shape[2], PENCERE)
    ytr = np.repeat(y[train], len(BASLANGICLAR))
    model = egit(Xtr, ytr)
    torch.save(model.state_dict(), MODELS / f"kisi_{s}.pt")

    Q = parcala(X[own])                             # test: (45, 5, 64, 128)
    with torch.no_grad():
        logit = model(torch.from_numpy(Q.reshape(-1, Q.shape[2], PENCERE)).unsqueeze(1))
        p_sag = torch.softmax(logit, 1)[:, 1].numpy().reshape(len(Q), len(BASLANGICLAR))

    yt = y[own]
    acc_pencere = [balanced_accuracy_score(yt, (p_sag[:, w] > 0.5).astype(int))
                   for w in range(len(BASLANGICLAR))]
    p_ort = p_sag.mean(1)
    acc_nihai = balanced_accuracy_score(yt, (p_ort > 0.5).astype(int))

    for d, (gercek, r) in enumerate(zip(yt, run[own])):
        for w, b in enumerate(BASLANGICLAR):
            probs.append({"subject": s, "deneme": d, "run": int(r), "y_true": classes[gercek],
                          "pencere": w, "t_bas": b / SF, "t_son": (b + PENCERE) / SF,
                          "p_sag": float(p_sag[d, w])})
    ozet.append({"subject": s, "n_deneme": int(own.sum()), "n_egitim_deneme": int(train.sum()),
                 "acc_tek_pencere_ort": float(np.mean(acc_pencere)),
                 **{f"acc_pencere_{w}": float(a) for w, a in enumerate(acc_pencere)},
                 "acc_nihai": float(acc_nihai)})
    pd.DataFrame(probs).to_csv(F_PROB, index=False)
    pd.DataFrame(ozet).to_csv(F_OZET, index=False)
    print(f"Kişi {s:2d}: tek pencere ort {np.mean(acc_pencere):.3f} | nihai {acc_nihai:.3f} | "
          f"{time.time() - t0:.0f} s", flush=True)

print("\nÖzet:\n", pd.DataFrame(ozet)[["subject", "acc_tek_pencere_ort", "acc_nihai"]].to_string(index=False))
