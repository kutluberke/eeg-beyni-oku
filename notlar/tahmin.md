# Ölçüm öncesi tahmin (sonradan DEĞİŞTİRİLMEZ)

Tarih: 27 Kasım 2026, model eğitilmeden önce.

Model: EEGNet, 1 s parçalarla eğitilir, yeni kişi (LOSO). Deneme 0,5 s adımlı 5 pencereyle okunur.
Karşılaştırma: önceki projedeki tam deneme (3 s) modelinin yeni kişi doğruluğu.

| Kişi | Rol | Önceki (3 s) | Tahmin: tek 1 s pencere | Tahmin: 5 pencere ortalaması (nihai) |
|---|---|---|---|---|
| 7 | kolay | %95,7 | ~%80 | ~%88 (aralık %80-96) |
| 33 | orta | %73,1 | ~%62 | ~%67 (aralık %55-78) |
| 5 | zor | %47,3 | ~%50 | ~%50 (aralık %40-60) |

Gerekçe: 1 s pencere, 3 s denemenin üçte birini görür, bu yüzden tek pencere daha zayıf olmalı. Ortalama alınca kaybın bir kısmı geri gelir ama tamamı gelmez.
Not: kişi başı 45 deneme var. Bu kadar az denemede tek kişinin doğruluğu kabaca ±7 puan oynar, küçük farkları yorumlama.

Berke'nin tahmini (nihai, 7 / 33 / 5): %67, %82, %48

---

## Ölçüm sonrası (27 Kasım 2026, 01_kayan_pencere.py; yukarıdaki satırlar değiştirilmedi)

| Kişi | Rol | Tek 1 s pencere (ort.) | Nihai (5 pencere ort.) | Asistan tahmini | Berke tahmini |
|---|---|---|---|---|---|
| 7 | kolay | %82,9 | %90,9 | ~%88 | %67 |
| 33 | orta | %66,5 | %68,2 | ~%67 | %82 |
| 5 | zor | %54,3 | %51,8 | ~%50 | %48 |

Kısaca: sıralama beklendiği gibi çıktı (7 > 33 > 5). Kişi 5'te model şans düzeyinde. 45 denemede tek kişinin doğruluğu kabaca ±7 puan oynadığı için %51,8 ile %54,3 arasındaki fark anlamlı değil.

---

## İpucu kuralı: ölçüm öncesi tahmin (27 Kasım 2026, 03_ipucu.py yazılmadan önce)

Oyundaki ipucu çubukları basit bir kurala dayanır (model değil): 0,5-3 s arasında C3 ve C4'te 8-13 Hz (mu ritmi) gücü.
Her kanalın gücü o kişinin 45 denemedeki medyanına bölünür (etiket kullanılmaz). Kural: C3 göreli olarak C4'ten zayıfsa "sağ el", tersi "sol el".
Neden: bir eli hayal edince karşı taraftaki motor bölgede mu ritmi zayıflar.

Tahmin (yapay zekâ asistanı), kuralın dengeli doğruluğu: kişi 7 ~%65, kişi 33 ~%55, kişi 5 ~%50. Yani ipucu modelden belirgin şekilde zayıf olmalı.

### İpucu kuralı: ölçüm sonrası (03_ipucu.py, Berke'nin makinesinde; yukarıdaki tahmin değiştirilmedi)

| Kişi | İpucu kuralı | Tahmin | Model (tanımayan) |
|---|---|---|---|
| 7 | %66,6 | ~%65 | %90,9 |
| 33 | %75,6 | ~%55 | %68,2 |
| 5 | %57,7 | ~%50 | %51,8 |

Kişi 33'te tahmin çok tuttu değil: kural beklenenden ~20 puan iyi çıktı ve modeli geçti. Olası açıklama: kural kişinin kendi ortalamasını kullanıyor (etiketsiz bir tür kişiye uyum), model o kişiyi hiç görmedi. 45 denemede ±7 puan oynama var.

---

## Kişiye özel model ("tanıyan model"): ölçüm öncesi tahmin (27 Kasım 2026, 04_kisi_ici.py çalışmadan önce)

Kurgu: aynı EEGNet, aynı 1 s parçalar ve 5 pencere, ama SADECE oyundaki kişinin kendi verisiyle eğitilir.
Sızıntı yok: koşu bazlı 3 katlı CV (kişinin 3 koşusu var, her denemenin olasılığı o denemenin koşusu eğitimde yokken üretilir). Eğitim kat başına ~30 deneme (x5 parça). 300 epoch, lr 1e-3, batch 64, seed 42 (önceki projenin "aynı kişi" ayarı).
Karşılaştırma: önceki projede 3 s tam deneme, aynı kişi (Mod A): 7 %91,0, 33 %64,3, 5 %42,0.

Tahmin (yapay zekâ asistanı), nihai dengeli doğruluk: kişi 7 ~%80, kişi 33 ~%60, kişi 5 ~%45. Gerekçe: 30 deneme çok az; tanımayan model (1755 deneme) çoğu kişide daha iyi çıkmalı.

Berke'nin tahmini (7 / 33 / 5): %64, %73, %45

### Kişiye özel model: ölçüm sonrası (04_kisi_ici.py, Berke'nin makinesinde; yukarıdaki tahminler değiştirilmedi)

| Kişi | Tanıyan (nihai) | Tanıyan (tek pencere ort.) | Tanımayan (nihai) | Asistan tahmini | Berke tahmini |
|---|---|---|---|---|---|
| 7 | %91,0 | %81,5 | %90,9 | ~%80 | %64 |
| 33 | %80,1 | %68,1 | %68,2 | ~%60 | %73 |
| 5 | %46,7 | %51,8 | %51,8 | ~%45 | %45 |

Kısaca: kişi 7'de iki model aynı. Kişi 33'te kişinin kendi 30 denemesi 1755 yabancı denemeden ~12 puan daha iyi iş çıkardı (45 denemede ±7 puan oynama var, yön göstergesi). Kişi 5'te iki model de şans düzeyinde, yani bu kişinin verisinde iki modelin de yakalayabildiği bir sinyal yok. 33'te Berke'nin tahmini asistanınkinden daha yakın çıktı.
