r"""Beyni oku, 3. adım: oyun verisini küçük bir JSON'a yazar (site/oyun_data.json).

Ne yazar (kişi başına): rol, nihai doğruluk ve 45 denemenin her biri için
  - doğru cevap (L/R),
  - 5 penceredeki "sağ el" olasılığı (01_kayan_pencere.py çıktısından, değiştirilmeden),
  - ekranda akacak EEG: C3, Cz, C4 kanalları, 0-3 s, 64 Hz, 2-30 Hz filtreli, µV.
Filtre YALNIZCA ekrandaki çizgi içindir; model filtresiz veriyle eğitildi/test edildi.

Çalıştır:  python -u 02_json_export.py
"""
import json
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import mne
mne.set_log_level("ERROR")

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import balanced_accuracy_score
from moabb.utils import set_download_dir

ROOT = Path(__file__).resolve().parent
VERI = ROOT.parent / "eeg_genelleme" / "data"       # salt okunur
assert (VERI / "MNE-eegbci-data").exists(), f"Veri klasörü bulunamadı: {VERI}"
set_download_dir(str(VERI))
from moabb.datasets import PhysionetMI
from moabb.paradigms import MotorImagery

OYUN = {7: "kolay", 33: "orta", 5: "zor"}
KANALLAR = ["C3", "Cz", "C4"]
SF, SF_EKRAN = 128, 64
F_PROB = ROOT / "results" / "01_olasiliklar.csv"
F_OZET = ROOT / "results" / "01_ozet.csv"
F_OUT = ROOT / "site" / "oyun_data.json"
F_OUT.parent.mkdir(exist_ok=True)

probs = pd.read_csv(F_PROB)
ozet = pd.read_csv(F_OZET).set_index("subject")

ds = PhysionetMI(imagined=True)
paradigm = MotorImagery(n_classes=2, events=["left_hand", "right_hand"], resample=SF)
sos = butter(4, [2, 30], btype="bandpass", fs=SF, output="sos")

out = {"kanallar": KANALLAR, "sf": SF_EKRAN, "sure_s": 3,
       "pencere_son_s": sorted(probs["t_son"].unique().tolist()), "kisiler": []}

for s, rol in OYUN.items():
    epochs, y_str, meta = paradigm.get_data(dataset=ds, subjects=[s], return_epochs=True)
    assert epochs.info["sfreq"] == SF, f"Örnekleme hızı beklenmedik: {epochs.info['sfreq']}"
    X = (epochs.get_data(picks=KANALLAR) * 1e6)[:, :, :3 * SF]        # µV, 0-3 s
    y_str = np.asarray(y_str, dtype=str)

    p = probs[probs["subject"] == s].sort_values(["deneme", "pencere"])
    P = p["p_sag"].to_numpy().reshape(-1, 5)
    y_csv = p.groupby("deneme")["y_true"].first().to_numpy()
    # sıra kontrolü: JSON'daki EEG ile olasılıklar aynı denemeye ait olmalı
    assert len(y_csv) == len(y_str) and (y_csv == y_str).all(), f"Kişi {s}: deneme sırası tutmuyor"

    eeg = sosfiltfilt(sos, X, axis=-1)[:, :, ::SF // SF_EKRAN]          # 64 Hz
    acc = balanced_accuracy_score(y_str == "right_hand", P.mean(1) > 0.5)
    assert abs(acc - ozet.loc[s, "acc_nihai"]) < 1e-9, f"Kişi {s}: doğruluk 01 ile tutmuyor"

    out["kisiler"].append({
        "id": int(s), "rol": rol, "dogruluk": round(float(acc), 3),
        "denemeler": [{"dogru": "R" if yt == "right_hand" else "L",
                       "p_sag": [round(float(v), 3) for v in P[d]],
                       "eeg": [[round(float(v), 1) for v in ch] for ch in eeg[d]]}
                      for d, yt in enumerate(y_str)]})
    print(f"Kişi {s:2d} ({rol}): {len(y_str)} deneme | nihai doğruluk {acc:.3f} | 01 ile tutuyor", flush=True)

F_OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(f"\nYazıldı: site/oyun_data.json ({F_OUT.stat().st_size / 1024:.0f} KB)")
