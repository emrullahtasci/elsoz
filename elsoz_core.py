"""
ElSöz çekirdek modülü.

Hem canlı uygulama (elsoz_canli.py) hem de notebook (ElSoz.ipynb) bu dosyadaki
fonksiyonları kullanır. Böylece aynı mantık iki yerde ayrı ayrı yazılmaz.

İçerik:
    1) Cümleler      : cumleler.json dosyasını okuma, mod + harekete göre cümle bulma
    2) Ön işleme     : parlaklık ölçme, CLAHE, el maskesi (eşikleme + morfoloji)
    3) Hareket tanıma: 21 el noktasından (landmark) hareketi bulma
    4) Karar mantığı : yanlış tetiklenmeyi önleyen tutma süresi ve bekleme süresi
"""

import json
import math

import cv2
import numpy as np

# Sistemin tanıdığı hareketler
HAREKETLER = ["acik_avuc", "basparmak_yukari", "basparmak_asagi",
              "isaret", "zafer", "yumruk", "acil"]

MODLAR = ["genel", "eczane", "market", "taksi", "hastane"]


# ============================================================
# 1) CÜMLELER
# ============================================================
def cumleleri_yukle(yol="cumleler.json"):
    with open(yol, encoding="utf-8") as dosya:
        return json.load(dosya)


def cumle_bul(cumleler, mod, hareket):
    """Önce her modda aynı olan (sabit) cümlelere, sonra moda özel cümlelere bakar."""
    if hareket in cumleler["sabit"]:
        return cumleler["sabit"][hareket]
    return cumleler["modlar"][mod].get(hareket)


# ============================================================
# 2) ÖN İŞLEME
# ============================================================
def parlaklik(bgr_img):
    """Görüntünün ortalama parlaklığı (0-255). Düşükse ortam karanlık demektir."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def clahe_uygula(bgr_img, clip_limit=2.0, grid=(8, 8)):
    """Renkli görüntüye CLAHE uygular.

    Derste CLAHE'yi gri görüntüye uyguladık. Renkli görüntüde renkleri bozmamak için
    görüntüyü LAB renk uzayına çeviriyoruz: L kanalı parlaklık, A ve B kanalları renk.
    CLAHE'yi sadece L (parlaklık) kanalına uygulayıp geri BGR'a dönüyoruz.
    """
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l_kanal, a_kanal, b_kanal = cv2.split(lab)
    my_clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid)
    l_kanal = my_clahe.apply(l_kanal)
    return cv2.cvtColor(cv2.merge((l_kanal, a_kanal, b_kanal)), cv2.COLOR_LAB2BGR)


def ten_maskesi(bgr_img):
    """Ten rengine göre eşikleme yapar, ham maskeyi döndürür.

    YCrCb renk uzayında ten rengi, Cr ve Cb kanallarında dar bir aralıkta toplanır
    ve parlaklıktan (Y) az etkilenir. Bu aralıktaki pikseller 255 (beyaz), diğerleri 0 olur.
    """
    ycrcb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)
    alt = np.array([0, 133, 77], dtype=np.uint8)
    ust = np.array([255, 173, 127], dtype=np.uint8)
    return cv2.inRange(ycrcb, alt, ust)


def maske_temizle(maske, kernel_boyutu=5):
    """Morfolojik işlemlerle maskeyi temizler.
    Opening : küçük beyaz gürültüleri siler (önce erozyon, sonra genişleme)
    Closing : elin içindeki küçük siyah delikleri kapatır (önce genişleme, sonra erozyon)
    """
    my_kernel = np.ones((kernel_boyutu, kernel_boyutu), dtype=np.uint8)
    acilmis = cv2.morphologyEx(maske, cv2.MORPH_OPEN, my_kernel)
    kapanmis = cv2.morphologyEx(acilmis, cv2.MORPH_CLOSE, my_kernel)
    return acilmis, kapanmis


def el_kutusu(landmarks, genislik, yukseklik, pay=25):
    """21 el noktasını çevreleyen dikdörtgeni piksel olarak döndürür: (x1, y1, x2, y2)."""
    xs = [int(n.x * genislik) for n in landmarks]
    ys = [int(n.y * yukseklik) for n in landmarks]
    x1, y1 = max(min(xs) - pay, 0), max(min(ys) - pay, 0)
    x2, y2 = min(max(xs) + pay, genislik), min(max(ys) + pay, yukseklik)
    return x1, y1, x2, y2


# ============================================================
# 3) HAREKET TANIMA
# ============================================================
# MediaPipe el noktaları: 0 bilek, 4 baş parmak ucu, 8 işaret ucu, 12 orta ucu,
# 16 yüzük ucu, 20 serçe ucu. Her parmağın ucundan 2 önceki nokta o parmağın orta eklemi (PIP).

def mesafe(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def parmak_durumu(n):
    """Her parmak için açık (True) / kapalı (False) bilgisini döndürür.

    Kural: Parmak açıksa ucu bileğe, orta ekleminden daha uzaktır.
    Mesafe kullandığımız için el döndüğünde de (yana yattığında) çalışır.
    """
    bilek = n[0]
    acik = {}
    for ad, uc, pip in [("isaret", 8, 6), ("orta", 12, 10),
                        ("yuzuk", 16, 14), ("serce", 20, 18)]:
        acik[ad] = mesafe(n[uc], bilek) > mesafe(n[pip], bilek)

    # Baş parmak farklı yöne açılır: ucu avuç merkezinden (9) ve işaret kökünden (5) uzaksa açık
    el_boyu = mesafe(n[0], n[9])
    acik["bas"] = (mesafe(n[4], n[9]) > mesafe(n[3], n[9])) and \
                  (mesafe(n[4], n[5]) > 0.5 * el_boyu)
    return acik


def hareketi_bul(n):
    """21 noktadan hareketin adını döndürür. Emin değilse None döndürür."""
    p = parmak_durumu(n)
    isaret, orta, yuzuk, serce = p["isaret"], p["orta"], p["yuzuk"], p["serce"]

    if isaret and orta and yuzuk and serce and p["bas"]:
        return "acik_avuc"

    if not (isaret or orta or yuzuk or serce):
        if not p["bas"]:
            return "yumruk"
        # Baş parmak açık: bileğin belirgin üstünde mi altında mı? (görüntüde y aşağı doğru büyür)
        fark = n[4].y - n[0].y
        el_boyu = mesafe(n[0], n[9])
        if fark < -0.3 * el_boyu:
            return "basparmak_yukari"
        if fark > 0.3 * el_boyu:
            return "basparmak_asagi"
        return None

    if isaret and not orta and not yuzuk and serce:
        return "acil"          # işaret + serçe açık ("boynuz" işareti)
    if isaret and not orta and not yuzuk and not serce:
        return "isaret"
    if isaret and orta and not yuzuk and not serce:
        return "zafer"
    return None


# ============================================================
# 4) KARAR MANTIĞI
# ============================================================
class KararMantigi:
    """Yanlış tetiklenmeyi önler.

    - Hareket en az `tutma_suresi` saniye boyunca aynı kalmalı.
    - İki cümle arasında en az `bekleme_suresi` saniye geçmeli.
    - El aynı hareketi tutmaya devam etse de cümle bir kez söylenir.
    """

    def __init__(self, tutma_suresi=0.8, bekleme_suresi=2.5):
        self.tutma_suresi = tutma_suresi
        self.bekleme_suresi = bekleme_suresi
        self.aday = None
        self.baslangic = 0.0
        self.soylendi = False
        self.son_soyleme = float("-inf")

    def guncelle(self, hareket, simdi):
        """Söylenmesi gereken hareketi (yoksa None) ve tutma ilerlemesini (0-1) döndürür."""
        if hareket != self.aday:                 # hareket değişti: süreyi baştan başlat
            self.aday, self.baslangic, self.soylendi = hareket, simdi, False
        if self.aday is None:
            return None, 0.0

        oran = min((simdi - self.baslangic) / self.tutma_suresi, 1.0)
        bekleme_doldu = simdi - self.son_soyleme >= self.bekleme_suresi
        if oran >= 1.0 and not self.soylendi and bekleme_doldu:
            self.soylendi = True
            self.son_soyleme = simdi
            return self.aday, oran
        return None, oran
