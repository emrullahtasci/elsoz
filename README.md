# ElSöz

Konuşma engelli bireylerin temel ihtiyaçlarını yüz ve el hareketleriyle sesli olarak anlatmasını sağlayan görüntü işleme projesi.

Kamera kullanıcının yüz ve el hareketlerini tanır; ilgili Türkçe cümleyi sesli okur ve ekranda büyük yazıyla gösterir.

## Problem

Konuşma engelli bir birey evde ve günlük hayatta temel ihtiyaçlarını (acıktım, su, tuvalet, başım ağrıyor, evet/hayır) çevresindekilere hızlıca anlatamıyor. Yazmak yavaş, karşı taraf çoğu zaman işaret dili bilmiyor.

## Hareketler

Hareketler herkesin anlayacağı doğal hareketlerdir ve ezber gerektirmez. Türkçedeki "cık" (başı yukarı kaldırmak = hayır) de tanınır. Aynı bölgede elin şekli anlamı değiştirir (ağızda el = acıktım, ağızda içmek işareti = su).

| Hareket | Cümle |
|---|---|
| **Baş** | |
| Başı aşağı sallamak | Evet. |
| Başı yukarı kaldırmak ("cık") ya da sağa-sola sallamak | Hayır. |
| **Yüz** | |
| Gözleri kapatmak (1 sn) | Yorgunum, dinlenmek istiyorum. |
| Kaş kaldırmak | Anlamadım, tekrar eder misin? |
| Gülümsemek | Teşekkür ederim. |
| Mutsuz yüz (dudak köşeleri aşağı) | Üzgünüm, canım sıkkın. |
| Dudak büzmek | Seni seviyorum. |
| Esnemek | Uykum geldi. |
| **El yüzde** | |
| Eli ağıza götürmek | Acıktım. |
| İçmek işareti ağızda (başparmak ağızda, serçe açık) | Su içmek istiyorum. |
| Eli buruna götürmek | Burada kötü bir koku var. |
| Bir gözü göstermek | Tabletten video izlemek istiyorum. |
| Elle iki gözü birden kapatmak | Uykum var. |
| Eli alına götürmek | Başım ağrıyor. |
| Eli karna koymak (avuç açık; kamera karnı görmeli) | Karnım ağrıyor. |
| Ayakta kasık bölgesini göstermek (işaret parmağı ya da avuç; kamera tüm vücudu görmeli) | Tuvalete gitmem lazım. |
| Saçları göstermek | Berbere gitmek istiyorum. |
| Eli boğaza götürmek (boğulma işareti) | Boğazımda bir şey kaldı, yardım et! |
| Eli kulağa götürmek | Seni duyamadım, biraz yüksek konuşur musun? |
| Telefon işareti kulakta | Ailemi arar mısın? |
| **İki el / el hareketi** | |
| İki el havada | Acil yardım lazım! Lütfen 112'yi arayın. |
| İki el birleşik yanakta (uyku) | Uykum geldi. |
| İki yumruk (direksiyon tutar gibi) | Arabayla gezmek istiyorum. |
| El sallamak | Bakar mısın? Bir şey söyleyeceğim. |
| **El şekli** | |
| İşaret parmağı (1) | Bir dakika bekler misin? |
| Avuç karşıya, parmaklar yukarı (dur) | Dur! |
| Başparmak yukarı / aşağı | Evet. / Hayır. |
| Serçe parmak | Tuvalete gitmem lazım. |
| Tek yumruk | Oyun oynamak istiyorum. |

Cümleler `cumleler.json` dosyasındadır ve kullanıcının ihtiyacına göre değiştirilebilir. Bir hareketi kapatmak için o satırı silmek yeterlidir.

## Özellikler

- **Yanlış tetiklenmeyi önleme:** el hareketi 0.8 sn sabit tutulmadan konuşmaz, iki cümle arasında 2.5 sn bekler
- **Baş açısı (solvePnP):** genel bir 3B yüz modeli ile ifadelerle oynamayan 7 yüz noktası (burun, göz köşeleri, alın) eşleştirilerek baş eğimi, yönü ve yatması derece olarak hesaplanır; gülümsemek ya da esnemek baş açısını bozmaz
- **Baş hareketi:** başın normal duruşu otomatik öğrenilir; uzun süre aşağı bakmak (örneğin telefona bakmak) "evet" sayılmaz
- **Kişiye uyum:** açılışta 2 saniye nötr yüz öğrenilir; göz, kaş ve ağız ifadeleri bu nötr değerlere oranla tanınır (`o` tuşu ile yeniden öğrenilir)
- **Karanlık ortam:** parlaklık düşükse otomatik CLAHE ön işlemesi
- **Test modu:** doğruluk ve yanlış tetiklenme ölçümü için kayıt

## Yöntem

```
Kamera karesi → parlaklık ölçümü → (karanlıksa) CLAHE
  ├─ MediaPipe Hands (2 el, her birinde 21 nokta) → parmak eklem açıları → el şekli,
  │    bilek hareketi → el sallama, iki elin konumu → iki el hareketleri
  └─ MediaPipe Face Mesh (468 yüz noktası)
       ├─ solvePnP → baş açıları (derece) → baş sallama
       ├─ göz açıklığı (EAR), kaş yüksekliği, ağız genişliği / açıklığı / köşeleri → nötr yüze göre ifade
       └─ parmak ucunun ağız/burun/göz/alın/saç/boğaz/kulak/karın/kasık noktalarına uzaklığı + el şekli → eli yüze götürme
→ karar mantığı (tutma + bekleme süresi) → cümle → ses + ekran
```

Notebook'ta ayrıca el bölgesi üzerinde eşikleme (YCrCb ten rengi) ve morfolojik işlemler (opening, closing) gösterilir.

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `ElSoz.ipynb` | Adım adım yöntem, görsel çıktılar ve değerlendirme |
| `elsoz_canli.py` | Kamerayla canlı uygulama |
| `elsoz_core.py` | Ortak fonksiyonlar: ön işleme, el ve yüz hareketi tanıma, karar mantığı |
| `cumleler.json` | Hareket → cümle eşleşmeleri |
| `kontrol.py` | Kurulum kontrolü (Python, MediaPipe, kamera, Türkçe ses) |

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
python kontrol.py
python elsoz_canli.py
```

Açılışta 2 saniye kameraya normal bak (nötr yüz öğreniliyor). Tuşların çalışması için önce kamera penceresine bir kez tıkla.

| Tuş | İşlev |
|---|---|
| `o` | Nötr yüzü yeniden öğren |
| `c` | CLAHE: otomatik / açık / kapalı |
| `d` | Ayrıntı satırları: baş eğimi, ağız açıklığı, el-yüz uzaklığı, parmak açıları |
| `t` | Test modu aç/kapat |
| `q` | Çıkış |

**Test modunda** hareketi yapmadan önce beklenen hareketin tuşuna bas: `v`/`x` baş evet/hayır, `g` göz kapalı, `u` kaş kalkık, `l` gülümseme, `7` mutsuz, `p` dudak büzme, `s` esneme, `m` el ağızda, `1` su, `b` el burunda, `4` el gözde, `z` iki gözü kapatma, `f` el alında, `5` el saçta, `8` el boğazda, `9` el karında, `r` kasığı göstermek, `k` el kulakta, `2` telefon, `w` el sallama, `y` işaret (bir dakika), `a` avuç karşıya, `3` serçe, `6` yumruk, `e`/`h` başparmak yukarı/aşağı, `i` iki el havada, `j` eller yanakta, `0` iki yumruk, `n` hareket yok (yanlış tetiklenme testi). Sonuçlar `elsoz_log.csv` dosyasına yazılır ve notebook'un son bölümünde hata matrisiyle değerlendirilir.

**Türkçe ses:** macOS'ta sistemin "Yelda" sesi, Windows'ta yüklüyse Türkçe konuşma paketi kullanılır (Ayarlar → Saat ve dil → Konuşma).

## Sonuçlar

Ölçümler test modu ile alınmıştır (her hareket için 20 deneme).

| Ölçüm | Sonuç |
|---|---|
| Genel doğruluk | % … |
| Baş evet / hayır | % … / % … |
| El ağızda / su / burunda / gözde / alında / saçta / boğazda / karında / kulakta / telefon | % … / % … / % … / % … / % … / % … / % … / % … / % … / % … |
| İki el havada / eller yanakta / iki yumruk / el sallama | % … / % … / % … / % … |
| Bir dakika (1) / avuç karşıya / serçe / yumruk / başparmak | % … / % … / % … / % … / % … |
| Göz kapama / kaş / gülümseme / mutsuz / dudak büzme / esneme | % … / % … / % … / % … / % … / % … |
| Karanlıkta doğruluk (CLAHE kapalı / açık) | % … / % … |
| Yanlış tetiklenme (2 dakika doğal hareket) | … kez |
| Hareketten sese geçen süre | ~ … sn |

Hata matrisi ve ayrıntılar: `ElSoz.ipynb`, Adım-10.

Demo videosu: …

## Sınırlılıklar

- Karın ve kasık noktaları yüzden tahmin edilir; laptop kamerası bu bölgeleri görmüyorsa bu hareketler çalışmaz. Kasık hareketi ayakta ve kameradan 2-3 metre uzakta yapılmalıdır; oturan birinin kucağında duran açık eller yanlışlıkla tetikleyebilir.
- El yüzü kapattığında yüz noktaları kaybolabilir; sistem son yüz ölçümünü 1.5 saniye saklar.
- Gülümseme gibi doğal ifadeler istemeden tetiklenebilir; gerekirse `cumleler.json`'dan kapatılabilir.
- Hareketler işaret dili değildir; eşikler kişiye ve kamera açısına göre ayar gerektirebilir (`elsoz_core.py` içindeki ayar değerleri).

## Geliştirme fikirleri

- Baş hareketi eşiklerinin de kişiye göre otomatik ayarlanması
- El ve yüz noktalarıyla eğitilmiş bir sınıflandırıcı (yapay sinir ağı)
- Karşı tarafın konuşmasını yazıya çeviren iki yönlü sohbet ekranı
