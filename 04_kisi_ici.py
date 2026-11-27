r"""Beyni oku: kişiye özel ("tanıyan") model.

Oyundaki 3 kişi için EEGNet YALNIZCA o kişinin kendi verisiyle eğitilir. Sızıntı yok:
koşu bazlı 3 katlı CV; her denemenin olasılığı, o denemenin koşusu eğitimde yokken üretilir.
Model, parçalar ve pencereler 01_kayan_pencere.py ile aynı (1 s parça, 0,5 s adım, 5 pencere).
Ayarlar ölçümden önce sabitlendi (notlar/tahmin.md): 300 epoch, lr 1e-3, batch 64, seed 42.

Çıktı: results/04_kisi_ici_olasiliklar.csv, results/04_kisi_ici_ozet.csv,
site/oyun_data.json'a her deneme için "p_sag_tanir" ve kişi için "dogruluk_tanir".

Çalıştır:  python -u 04_kisi_ici.py   (CSV'ler Excel'de açıkken çalıştırma)
"""
import json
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

ROOT = Path(__file__).resolve().parent
VERI = ROOT.parent / "eeg_genelleme" / "data"       # salt okunur
assert (VERI / "MNE-eegbci-data").exists(), f"Veri klasörü bulunamadı: {VERI}"
set_download_dir(str(VERI))
from moabb.datasets import PhysionetMI
from moabb.paradigms import MotorImagery

SEED = 42
OYUN_KISILERI = [7, 33, 5]
SF = 128
PENCERE, ADIM = SF, SF // 2
BASLANGICLAR = list(range(0, 3 * SF - PENCERE + 1, ADIM))   # 5 pencere
EPOCH = 300
LR, BATCH = 1e-3, 64

OUT = ROOT / "results"
F_PROB = OUT / "04_kisi_ici_olasiliklar.csv"
F_OZET = OUT / "04_kisi_ici_ozet.csv"
F_JSON = ROOT / "site" / "oyun_data.json"


class EEGNet(nn.Module):            # 01_kayan_pencere.py ile aynı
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


ds = PhysionetMI(imagined=True)
paradigm = MotorImagery(n_classes=2, events=["left_hand", "right_hand"], resample=SF)
oyun = json.loads(F_JSON.read_text(encoding="utf-8"))
kisiler = {k["id"]: k for k in oyun["kisiler"]}

probs, ozet = [], []
for s in OYUN_KISILERI:
    t0 = time.time()
    X, y_str, meta = paradigm.get_data(dataset=ds, subjects=[s])
    X = (X * 1e6).astype(np.float32)[:, :, :3 * SF]
    y_str = np.asarray(y_str, dtype=str)
    y = (y_str == "right_hand").astype(np.int64)
    run = meta["run"].to_numpy()
    # sıra kontrolü: oyundaki denemelerle aynı sıra olmalı
    dogru_json = np.array([t["dogru"] for t in kisiler[s]["denemeler"]])
    assert (dogru_json == np.where(y == 1, "R", "L")).all(), f"Kişi {s}: deneme sırası tutmuyor"

    Q = parcala(X)                                            # (45, 5, 64, 128)
    p_sag = np.full((len(X), len(BASLANGICLAR)), np.nan)
    for r in sorted(set(run)):
        tr, te = run != r, run == r
        assert not (tr & te).any()
        Xtr = Q[tr].reshape(-1, Q.shape[2], PENCERE)
        ytr = np.repeat(y[tr], len(BASLANGICLAR))
        model = egit(Xtr, ytr)
        with torch.no_grad():
            lo = model(torch.from_numpy(Q[te].reshape(-1, Q.shape[2], PENCERE)).unsqueeze(1))
        p_sag[te] = torch.softmax(lo, 1)[:, 1].numpy().reshape(-1, len(BASLANGICLAR))
    assert not np.isnan(p_sag).any()

    acc_pencere = [balanced_accuracy_score(y, (p_sag[:, w] > 0.5).astype(int)) for w in range(len(BASLANGICLAR))]
    acc = balanced_accuracy_score(y, (p_sag.mean(1) > 0.5).astype(int))
    for d in range(len(X)):
        for w, b in enumerate(BASLANGICLAR):
            probs.append({"subject": s, "deneme": d, "run": run[d], "y_true": y_str[d], "pencere": w,
                          "t_bas": b / SF, "t_son": (b + PENCERE) / SF, "p_sag": float(p_sag[d, w])})
    ozet.append({"subject": s, "n_deneme": len(X), "acc_tek_pencere_ort": float(np.mean(acc_pencere)),
                 "acc_nihai": float(acc)})
    for t, p in zip(kisiler[s]["denemeler"], p_sag):
        t["p_sag_tanir"] = [round(float(v), 3) for v in p]
    kisiler[s]["dogruluk_tanir"] = round(float(acc), 3)
    print(f"Kişi {s:2d}: tek pencere ort {np.mean(acc_pencere):.3f} | nihai {acc:.3f} | {time.time() - t0:.0f} s", flush=True)

pd.DataFrame(probs).to_csv(F_PROB, index=False)
pd.DataFrame(ozet).to_csv(F_OZET, index=False)
F_JSON.write_text(json.dumps(oyun, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print("\nÖzet (tanıyan model):\n", pd.DataFrame(ozet).to_string(index=False))
print(f"Yazıldı: site/oyun_data.json ({F_JSON.stat().st_size / 1024:.0f} KB)")
