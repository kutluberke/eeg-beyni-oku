r"""Beyni oku, 5. adım: ipucu çubukları için mu ritmi gücü (model değil, basit kural).

Her deneme için 0,5-3 s arasında C3 ve C4'te 8-13 Hz gücü hesaplanır (site/oyun_data.json'daki
ekran EEG'sinden, 64 Hz). Her kanal o kişinin 45 denemedeki medyanına bölünür (etiket kullanılmaz):
1,0 = bu kişi için olağan, 0,8 = olağandan %20 zayıf.
Kural: C3 göreli gücü < C4 göreli gücü ise "sağ el", değilse "sol el".
Kuralın doğruluğu results/03_ipucu.csv'ye yazılır; değerler oyun_data.json'a eklenir.
Ön-kayıt: notlar/tahmin.md ("İpucu kuralı").

Çalıştır:  python -u 03_ipucu.py   (yalnızca numpy gerekir)
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
F = ROOT / "site" / "oyun_data.json"
F_CSV = ROOT / "results" / "03_ipucu.csv"
BAND = (8, 13)
T_BAS = 0.5                                     # ilk 0,5 s (ipucuna tepki) dışarıda


def dengeli(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))


d = json.loads(F.read_text(encoding="utf-8"))
sf, kan = d["sf"], d["kanallar"]
i3, i4 = kan.index("C3"), kan.index("C4")
satirlar = []
for k in d["kisiler"]:
    X = np.array([t["eeg"] for t in k["denemeler"]])[:, :, int(T_BAS * sf):]   # (45, 3, n)
    f = np.fft.rfftfreq(X.shape[-1], 1 / sf)
    spek = np.abs(np.fft.rfft(X * np.hanning(X.shape[-1]), axis=-1)) ** 2
    guc = spek[:, :, (f >= BAND[0]) & (f <= BAND[1])].mean(-1)               # (45, 3)
    rel = guc / np.median(guc, axis=0)
    y = [t["dogru"] for t in k["denemeler"]]
    kural = np.where(rel[:, i3] < rel[:, i4], "R", "L")
    acc = dengeli(y, kural)
    k["ipucu_dogruluk"] = round(acc, 3)
    for t, r in zip(k["denemeler"], rel):
        t["mu"] = [round(float(r[i3]), 2), round(float(r[i4]), 2)]           # [C3, C4]
    satirlar.append({"subject": k["id"], "rol": k["rol"], "ipucu_dogruluk": acc, "model_dogruluk": k["dogruluk"]})
    print(f"Kişi {k['id']:2d} ({k['rol']}): ipucu kuralı {acc:.3f} | model {k['dogruluk']:.3f}")

d["ipucu"] = {"band_hz": list(BAND), "t_bas_s": T_BAS}
F.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
with open(F_CSV, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(satirlar[0]))
    w.writeheader(); w.writerows(satirlar)
print(f"\nYazıldı: results/03_ipucu.csv ve site/oyun_data.json ({F.stat().st_size / 1024:.0f} KB)")
