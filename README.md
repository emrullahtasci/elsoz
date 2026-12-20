# ElSöz

Konuşma engelli bireyler için el hareketini Türkçe sese çeviren görüntü işleme projesi.

Kamera kullanıcının el hareketini tanır; seçili moda (eczane, market, taksi, hastane...) göre ilgili cümleyi sesli okur ve ekranda büyük yazıyla gösterir.

## Problem

Konuşma engelli bireyler günlük hayatta (eczane, market, taksi, hastane) derdini hızlıca anlatamıyor. Yazmak yavaş, karşı taraf çoğu zaman işaret dili bilmiyor.

## Özellikler

- **7 hareket:** açık avuç, evet (başparmak yukarı), hayır (başparmak aşağı), işaret, zafer, yumruk, acil (işaret + serçe)
- **5 mod:** genel, eczane, market, taksi, hastane. Toplam 23 farklı cümle
- **Acil durum:** her modda aynı hareket "Acil yardım lazım! Lütfen 112'yi arayın." der
- **Yanlış tetiklenmeyi önleme:** hareket 0.8 sn sabit tutulmadan konuşmaz, iki cümle arasında 2.5 sn bekler
- **Karanlık ortam:** parlaklık düşükse otomatik CLAHE ön işlemesi
- **Kişiselleştirme:** cümleler `cumleler.json` dosyasından okunur, kullanıcı değiştirebilir
- **Test modu:** doğruluk ve yanlış tetiklenme ölçümü için kayıt

## Yöntem

```
Kamera karesi → parlaklık ölçümü → (karanlıksa) CLAHE → MediaPipe ile 21 el noktası
→ parmak durumları → hareket → karar mantığı (tutma + bekleme süresi) → moda göre cümle → ses + ekran
```

Notebook'ta ayrıca el bölgesi üzerinde eşikleme (YCrCb ten rengi) ve morfolojik işlemler (opening, closing) gösterilir.

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `ElSoz.ipynb` | Adım adım yöntem, görsel çıktılar ve değerlendirme |
| `elsoz_canli.py` | Kamerayla canlı uygulama |
| `elsoz_core.py` | Ortak fonksiyonlar: ön işleme, hareket tanıma, karar mantığı |
| `cumleler.json` | Mod ve harekete göre cümleler |

## Kurulum

Python 3.10 önerilir (MediaPipe 0.10.21, Python 3.13'te çalışmaz).

```bash
conda create --name elsoz python=3.10 -y
conda activate elsoz
pip install -r requirements.txt
python -m ipykernel install --user --name elsoz
```

## Çalıştırma

```bash
python elsoz_canli.py
```

| Tuş | İşlev |
|---|---|
| `1`–`5` | Mod seç (genel, eczane, market, taksi, hastane) |
| `c` | CLAHE: otomatik / açık / kapalı |
| `t` | Test modu aç/kapat |
| `q` | Çıkış |

**Test modunda** hareketi yapmadan önce beklenen hareketin tuşuna bas: `a` açık avuç, `e` evet, `h` hayır, `y` işaret, `z` zafer, `b` yumruk, `r` acil, `n` hareket yok (yanlış tetiklenme testi). Sonuçlar `elsoz_log.csv` dosyasına yazılır ve notebook'un son bölümünde hata matrisiyle değerlendirilir.

**Türkçe ses:** macOS'ta sistemin "Yelda" sesi, Windows'ta yüklüyse Türkçe konuşma paketi kullanılır (Ayarlar → Saat ve dil → Konuşma).

## Sınırlılıklar

- Tek el ile çalışır.
- Hareketler kural tabanlıdır; çok yan açılarda hata yapabilir.
- Çok karanlık ortamda CLAHE de yetersiz kalabilir.

## Geliştirme fikirleri

- El noktalarıyla eğitilmiş yapay sinir ağı ile hareket sınıflandırma
- Karşı tarafın konuşmasını yazıya çeviren iki yönlü sohbet ekranı
