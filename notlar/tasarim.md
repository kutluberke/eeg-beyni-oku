# Beyni oku: tasarım kararları

Tarih: 27 Kasım 2026 (kod yazılmadan önce)

- Veri: PhysioNet MI (MOABB PhysionetMI), sol el / sağ el, 64 kanal, 128 Hz, şans %50, kişi başı 45 deneme.
- Kurgu: yeni kişi (LOSO). Oyundaki kişinin hiçbir verisi eğitimde yok; eğitim = diğer 39 kişi.
- Oyundaki kişiler: 7 (kolay), 33 (orta), 5 (zor). Seçim önceki projedeki tam deneme modelinin yeni kişi doğruluğuna göre yapıldı (sırasıyla %95,7, %73,1, %47,3). Yeni model bu sayıları tutturmayabilir.
- Model: EEGNet, 1 s'lik parçalarla eğitilir. Deneme (0-3 s) 0,5 s adımla kayan 1 s pencerelerle okunur: 5 ara olasılık. Nihai cevap = 5 olasılığın ortalaması.
- Site: statik. Tahminler önceden hesaplanıp JSON'a yazılır; tarayıcıda model çalışmaz.
- Kural: model yanılınca saklanmaz. Beklenen doğruluk ölçümden önce bu klasöre yazılır, sonradan değiştirilmez.
- Eğitim ayarları (ölçümden önce sabitlendi): her eğitim denemesinden test pencereleriyle aynı 5 parça (0-1, 0,5-1,5, ..., 2-3 s); 30 epoch, lr 1e-3, batch 64, seed 42, erken durdurma yok. Mimari önceki projedeki EEGNet-8,2.
- Veri önceki projenin indirdiği klasörden salt okunur kullanılır (../eeg_genelleme/data).
