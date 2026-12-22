# ElSöz

**Konuşma engelli bireylerin temel ihtiyaçlarını yüz ve el hareketleriyle sesli olarak anlatmasını sağlayan görüntü işleme projesi.**

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-0097A7)
![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Windows-lightgrey)

Kamera, kullanıcının başını, yüz ifadesini ve ellerini izler. Tanınan hareketin Türkçe cümlesini **sesli okur** ve ekranda **büyük yazıyla** gösterir. Hareketler herkesin anlayacağı doğal hareketlerdir: başı aşağı sallamak "evet", eli ağıza götürmek "acıktım", iki eli havaya kaldırmak "acil yardım" demektir.

---

## Problem

Konuşma engelli bir birey, evde ve günlük hayatta temel ihtiyaçlarını (acıktım, su, tuvalet, başım ağrıyor, evet/hayır) çevresindekilere hızlıca anlatamaz. Yazmak yavaştır; karşı taraf çoğu zaman işaret dili bilmez. ElSöz, kullanıcının zaten yaptığı doğal hareketleri anlamlı cümlelere çevirir. Karşı tarafın hiçbir şey öğrenmesi gerekmez.

## Hareketler

### Baş ve yüz

| Hareket | Cümle |
|---|---|
| Başı aşağı sallamak | Evet. |
| Başı yukarı kaldırmak ("cık") ya da sağa-sola sallamak | Hayır. |
| Gözleri kapatmak (1 sn) | Yorgunum, dinlenmek istiyorum. |
| Kaş kaldırmak | Anlamadım, tekrar eder misin? |
| Gülümsemek | Teşekkür ederim. |
| Dudak köşeleri aşağı (mutsuz yüz) | Üzgünüm, canım sıkkın. |
| Dudak büzmek | Seni seviyorum. |
| Esnemek | Uykum geldi. |

### El yüzde

| Hareket | Cümle |
|---|---|
| Eli ağıza götürmek | Acıktım. |
| İçmek işareti ağızda (başparmak ağızda, serçe açık) | Su içmek istiyorum. |
| Eli buruna götürmek | Burada kötü bir koku var. |
| Bir gözü göstermek | Tabletten video izlemek istiyorum. |
| Elle iki gözü kapatmak | Uykum var. |
| Eli alına götürmek | Başım ağrıyor. |
| Saçları göstermek | Berbere gitmek istiyorum. |
| Eli kulağa götürmek | Seni duyamadım, biraz yüksek konuşur musun? |
| Telefon işareti kulakta | Ailemi arar mısın? |
| Eli boğaza götürmek | Boğazımda bir şey kaldı, yardım et! |
| Avucu karna koymak | Karnım ağrıyor. |
| Ayakta kasık bölgesini göstermek | Tuvalete gitmem lazım. |

### Eller

| Hareket | Cümle |
|---|---|
| İki el havada | Acil yardım lazım! Lütfen 112'yi arayın. |
| El sallamak | Bakar mısın? Bir şey söyleyeceğim. |
| İşaret parmağı (1) | Bir dakika bekler misin? |
| Avuç karşıya, parmaklar yukarı | Dur! |
| Başparmak yukarı / aşağı | Evet. / Hayır. |
| Serçe parmak | Tuvalete gitmem lazım. |
| Tek yumruk | Oyun oynamak istiyorum. |
| İki yumruk (direksiyon tutar gibi) | Arabayla gezmek istiyorum. |
| İki el birleşik yanakta | Uykum geldi. |

Cümleler [`cumleler.json`](cumleler.json) dosyasındadır. Kullanıcının ihtiyacına göre değiştirilebilir; bir hareketi kapatmak için satırını silmek yeterlidir.

## Nasıl çalışır?

```mermaid
flowchart LR
    A[Kamera karesi] --> B{Karanlık mı?}
    B -- evet --> C[CLAHE]
    B -- hayır --> D
    C --> D[MediaPipe]
    D --> E[Hands<br/>2 el × 21 nokta]
    D --> F[Face Mesh<br/>468 nokta]
    E --> G[El şekli<br/>el sallama<br/>iki el]
    F --> H[solvePnP<br/>baş açıları]
    F --> I[Nötr yüze göre<br/>ifadeler]
    E & F --> J[Eli yüze<br/>götürme]
    G & H & I & J --> K[Karar mantığı]
    K --> L[Ses + ekran]
```

- **Parmak durumu:** Her parmağın orta eklemindeki açı hesaplanır; 150°'den büyükse parmak açık sayılır. Açı, elin dönmesinden ve kameraya uzaklığından etkilenmez.
- **Baş açısı:** `cv2.solvePnP`, genel bir 3B yüz modelinin **ifadelerle oynamayan 7 noktasını** (burun, göz köşeleri, alın) görüntüdeki karşılıklarıyla eşleştirir ve eğim, yön ve yatma açılarını derece olarak verir. Gülümsemek ya da esnemek baş açısını bozmaz.
- **Baş sallama:** Baş normal duruşundan 10°'den fazla inip 1 sn içinde geri dönerse "evet" sayılır. Uzun süre aşağı bakmak (telefona bakmak gibi) hareket sayılmaz.
- **Kişiye uyum:** Açılışta 2 saniye **nötr yüz** öğrenilir. Göz açıklığı (EAR), kaş yüksekliği ve ağız ölçümleri bu nötr değerlere oranla değerlendirilir; eşikler kişiye uyum sağlar.
- **Eli yüze götürme:** Parmak uçlarının ağız, burun, göz, alın, saç, kulak, boğaz ve karın noktalarına uzaklığı ölçülür; en yakın bölge seçilir. Aynı bölgede elin şekli anlamı değiştirir (ağızda el "acıktım", ağızda içmek işareti "su").
- **Yanlış tetiklenmeyi önleme:** Hareket en az 0.8 sn sabit tutulmalı, iki cümle arasında 2.5 sn geçmeli. Emin olunmayan durumda sistem konuşmaz. Sallanan ya da aşağı sarkan el "dur" sayılmaz.
- **Karanlık ortam:** Ortalama parlaklık düşükse görüntünün L (parlaklık) kanalına CLAHE uygulanır.

Yöntemin adım adım anlatımı ve görsel çıktıları [`ElSoz.ipynb`](ElSoz.ipynb) içindedir.

## Kurulum

Python **3.10** gerekir (MediaPipe 0.10.21'in el ve yüz modülleri daha yeni sürümlerde yoktur).

```bash
git clone https://github.com/emrullahtasci/elsoz.git
cd elsoz
conda create --name elsoz python=3.10 -y
conda activate elsoz
pip install -r requirements.txt
python kontrol.py
```

`kontrol.py`; Python sürümünü, paketleri, kamerayı ve Türkçe sesi kontrol eder, sorun varsa ne yapılacağını söyler.

**Türkçe ses:** macOS'ta sistemin "Yelda" sesi kullanılır (Sistem Ayarları → Erişilebilirlik → Sesli İçerik → Sesleri Yönet → Türkçe). Windows'ta Türkçe konuşma paketi gerekir (Ayarlar → Saat ve dil → Konuşma).

## Kullanım

```bash
python elsoz_canli.py
```

Açılışta 2 saniye kameraya normal bakın. Tuşlar için önce kamera penceresine bir kez tıklayın.

| Tuş | İşlev |
|---|---|
| `o` | Nötr yüzü yeniden öğren |
| `c` | CLAHE: otomatik / açık / kapalı |
| `d` | Ayrıntılar: baş açısı, göz/kaş/ağız oranları, el-yüz uzaklığı, parmak açıları |
| `t` | Test modu |
| `q` | Çıkış |

## Değerlendirme

**Test modunda** (`t`), hareketi yapmadan önce beklenen hareketin tuşuna basılır. Tuşlar ekranda listelenir; `n` "hareket yapmıyorum" demektir ve yanlış tetiklenmeyi ölçmek için kullanılır. Her tetiklenme `elsoz_log.csv` dosyasına beklenen ve algılanan hareketle birlikte yazılır. Notebook'un son bölümü bu kayıtlardan hata matrisini, doğruluğu, yanlış tetiklenme sayısını ve CLAHE açık/kapalı karşılaştırmasını çıkarır.

## Proje yapısı

```
elsoz/
├── elsoz_canli.py     Kamerayla canlı uygulama
├── elsoz_core.py      Ön işleme, el ve yüz hareketi tanıma, karar mantığı
├── cumleler.json      Hareket → cümle eşleşmeleri
├── ElSoz.ipynb        Adım adım yöntem, görsel çıktılar ve değerlendirme
├── kontrol.py         Kurulum kontrolü
└── requirements.txt
```

## Sınırlılıklar

- Hareketler işaret dili değildir. Kural tabanlıdır ve eşikler kişiye ve kamera açısına göre ayar gerektirebilir (`elsoz_core.py` içindeki ayar değerleri).
- El yüzü kapattığında yüz noktaları kaybolabilir; sistem son yüz ölçümünü 1.5 saniye kullanır.
- Karın ve kasık noktaları yüzden tahmin edilir; kamera bu bölgeleri görmüyorsa bu hareketler çalışmaz.
- Gülümseme gibi doğal ifadeler istemeden tetiklenebilir; gerekirse `cumleler.json` üzerinden kapatılabilir.
- Acil durum hareketleri (iki el havada, el boğazda) yardımcı amaçlıdır, acil durum sistemlerinin yerini tutmaz.

## Geliştirme fikirleri

- Baş hareketi eşiklerinin de kişiye göre otomatik ayarlanması
- El ve yüz noktalarıyla eğitilmiş bir sınıflandırıcı (yapay sinir ağı)
- Karşı tarafın konuşmasını yazıya çeviren iki yönlü sohbet ekranı

---

Emrullah Taşcı · Görüntü İşleme dersi projesi
