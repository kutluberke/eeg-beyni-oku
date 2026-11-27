# Beyni oku

EEG'den sol el / sağ el hayalini tahmin etme oyunu. Ziyaretçi her turda 3 saniyelik beyin sinyaline bakıp hangi elin hayal edildiğini tahmin ediyor; aynı denemeyi iki yapay zekâ modeli de tahmin ediyor:

- **Tanımayan model:** 39 başka kişinin verisiyle eğitildi, oyundaki kişiyi hiç görmedi (leave-one-subject-out).
- **Tanıyan model:** yalnızca oyundaki kişinin kendi kayıtlarıyla eğitildi (koşu bazlı 3 katlı çapraz doğrulama; test edilen denemenin kaydı eğitimde yok).

İsteğe bağlı bir ipucu (C3/C4 mu ritmi çubukları) ve "model bilecek mi?" yan bahsi var. Model tarayıcıda çalışmıyor: tahminler önceden hesaplanıp `site/oyun_data.json` dosyasına yazıldı, sayfa bunları canlıymış gibi oynatıyor.

Önceki proje: [eeg-new-subject-gap](https://github.com/kutluberke/eeg-new-subject-gap), aynı modelin yeni kişiye ne kadar genellendiğini ölçüyor.

## Sonuçlar (kişi başına 45 deneme, dengeli doğruluk, şans %50)

| Kişi | Oyundaki rol | Tanımayan model | Tanıyan model | İpucu kuralı |
|---|---|---|---|---|
| 7 | kolay | %90,9 | %91,0 | %66,6 |
| 33 | orta | %68,2 | %80,1 | %75,6 |
| 5 | zor | %51,8 | %46,7 | %57,7 |

Nasıl okunmalı: 45 denemede tek kişinin doğruluğu kabaca ±7 puan oynar, yani bunlar kanıt değil yön göstergesi. Kişi 7'de iki model eşit; kişi 33'te kişinin kendi verisi öne geçiyor; kişi 5'te iki model de şans düzeyinde. Kişiler, önceki projedeki "yeni kişi" doğruluğuna göre kolay/orta/zor olarak seçildi (en iyi kişi seçilip saklanmadı). Beklentiler ölçümden önce `notlar/` klasörüne yazıldı.

## Yöntem

- Veri: PhysioNet EEG Motor Movement/Imagery, hayal edilen sol/sağ el, ilk 40 kişi, 64 kanal, 128 Hz, 0-3 s (MOABB `PhysionetMI`).
- Model: EEGNet-8,2. 1 s'lik parçalarla eğitilir; deneme 0,5 s adımla kayan 5 pencereyle okunur, nihai cevap 5 olasılığın ortalaması. Seed 42, erken durdurma yok, test verisine göre ayar yok.
- İpucu: 0,5-3 s arasında C3 ve C4'te 8-13 Hz gücü, kişinin kendi medyanına bölünmüş (etiket kullanılmaz). Kural: C3 C4'ten zayıfsa "sağ el".
- Ekrandaki EEG yalnızca görüntü için 2-30 Hz filtrelenip 64 Hz'e indirildi; modeller filtresiz veriyle çalıştı.

## Dosyalar

| Dosya | Ne yapar |
|---|---|
| `01_kayan_pencere.py` | Tanımayan model, pencere olasılıkları → `results/01_*.csv` |
| `02_json_export.py` | Oyun verisi → `site/oyun_data.json` |
| `03_ipucu.py` | İpucu değerleri ve kuralın doğruluğu → `results/03_ipucu.csv` |
| `04_kisi_ici.py` | Tanıyan model → `results/04_*.csv` |
| `site/` | Statik oyun sayfası |
| `notlar/` | Tasarım kararları ve ölçüm öncesi tahminler |

Çalıştırma: Python 3.12, `pip install -r requirements.txt`, sonra scriptleri sırayla. Scriptler veriyi kardeş klasördeki önceki projenin indirdiği kopyadan okur (`../eeg_genelleme/data`); yoksa yolu değiştirin, MOABB veriyi indirir. Sayfayı yerelde görmek için: `cd site` ve `python -m http.server 8000`.

## Kaynaklar

- Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., Wolpaw, J. R. (2004). BCI2000: A general-purpose brain-computer interface (BCI) system. *IEEE Transactions on Biomedical Engineering*, 51(6), 1034-1043.
- Goldberger, A. L. ve ark. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215-e220.
- Lawhern, V. J. ve ark. (2018). EEGNet: a compact convolutional neural network for EEG-based brain-computer interfaces. *Journal of Neural Engineering*, 15(5), 056013.
- Aristimunha, B. ve ark. MOABB: Mother of All BCI Benchmarks. Zenodo.
- Gramfort, A. ve ark. (2013). MEG and EEG data analysis with MNE-Python. *Frontiers in Neuroscience*, 7, 267.

Veri PhysioNet üzerinden Open Data Commons Attribution License v1.0 (ODC-By) ile dağıtılıyor.

## Lisans

Kod: MIT (bkz. `LICENSE`).
