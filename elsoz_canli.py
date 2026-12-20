"""
ElSöz - Canlı uygulama.
Kameradaki el hareketini tanır, seçili moda göre Türkçe cümleyi sesli okur
ve ekranın altında büyük yazıyla gösterir.

Çalıştırma:  python elsoz_canli.py

Tuşlar:
    1-5 : mod seç (1 genel, 2 eczane, 3 market, 4 taksi, 5 hastane)
    c   : CLAHE modu değiştir (otomatik -> açık -> kapalı)
    t   : test modunu aç/kapat (rapordaki ölçümler için)
    q   : çıkış

Test modunda, hareketi yapmadan önce hangi hareketi yapacağını tuşla söylersin:
    a açık avuç | e evet | h hayır | y işaret | z zafer | b yumruk | r acil
    n hiçbir hareket yapmıyorum (yanlış tetiklenme testi)
Her tetiklenme log dosyasına "beklenen" ve "algılanan" hareketle birlikte yazılır.
"""

import csv
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import elsoz_core as ec

# ---------------- Ayarlar ----------------
KARANLIK_ESIGI = 90          # ortalama parlaklık bunun altındaysa CLAHE otomatik açılır
LOG_DOSYASI = "elsoz_log.csv"

TEST_TUSLARI = {
    "a": "acik_avuc", "e": "basparmak_yukari", "h": "basparmak_asagi",
    "y": "isaret", "z": "zafer", "b": "yumruk", "r": "acil", "n": "yok",
}
ETIKET = {
    "acik_avuc": "Açık avuç", "basparmak_yukari": "Evet", "basparmak_asagi": "Hayır",
    "isaret": "İşaret", "zafer": "Zafer", "yumruk": "Yumruk", "acil": "ACİL",
}


# ---------------- Seslendirme ----------------
class Seslendirici:
    """Cümleleri ayrı bir thread'de okur, böylece görüntü donmaz.
    macOS'ta sistemin 'say' komutunu (Türkçe ses: Yelda), diğerlerinde pyttsx3 kullanır."""

    def __init__(self):
        self.kuyruk = queue.Queue()
        threading.Thread(target=self._calis, daemon=True).start()

    def _calis(self):
        if sys.platform == "darwin" and shutil.which("say"):
            while True:
                metin = self.kuyruk.get()
                subprocess.run(["say", "-v", "Yelda", metin])
        else:
            import pyttsx3
            motor = pyttsx3.init()      # motor, kullanıldığı thread'de oluşturulmalı
            for ses in motor.getProperty("voices"):
                bilgi = (ses.id + " " + str(ses.name)).lower()
                if "turk" in bilgi or "tolga" in bilgi or "tr-tr" in bilgi or "tr_tr" in bilgi:
                    motor.setProperty("voice", ses.id)
                    break
            else:
                print("Uyari: Turkce ses bulunamadi, varsayilan ses kullaniliyor.")
            motor.setProperty("rate", 160)
            while True:
                motor.say(self.kuyruk.get())
                motor.runAndWait()

    def soyle(self, metin):
        self.kuyruk.put(metin)


# ---------------- Türkçe yazı ----------------
# cv2.putText Türkçe karakterleri (ç, ş, ğ, ı, ö, ü) basamaz. Bu yüzden yazıyı PIL ile çiziyoruz.
FONT_ADAYLARI = [
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def font_yukle(boyut):
    for yol in FONT_ADAYLARI:
        if os.path.exists(yol):
            return ImageFont.truetype(yol, boyut)
    return ImageFont.load_default()


FONT_BUYUK, FONT_KUCUK = font_yukle(26), font_yukle(20)


def satirlara_bol(metin, font, max_genislik):
    """Uzun cümleyi ekran genişliğine sığacak şekilde satırlara böler."""
    satirlar, satir = [], ""
    for kelime in metin.split():
        deneme = (satir + " " + kelime).strip()
        if font.getlength(deneme) <= max_genislik:
            satir = deneme
        else:
            satirlar.append(satir)
            satir = kelime
    if satir:
        satirlar.append(satir)
    return satirlar


def yazilari_ciz(kare, yazilar):
    """yazilar: [(metin, (x, y), font, (R, G, B)), ...]"""
    pil_img = Image.fromarray(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
    cizici = ImageDraw.Draw(pil_img)
    for metin, konum, font, renk in yazilar:
        cizici.text(konum, metin, font=font, fill=renk)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# ---------------- Ana döngü ----------------
def main():
    cumleler = ec.cumleleri_yukle()
    eller = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.7,
                                     min_tracking_confidence=0.6)
    cizim = mp.solutions.drawing_utils
    ses = Seslendirici()
    karar = ec.KararMantigi(tutma_suresi=0.8, bekleme_suresi=2.5)
    kamera = cv2.VideoCapture(0)

    mod = "genel"
    clahe_modu = "otomatik"          # otomatik / acik / kapali
    test_modu = False
    beklenen = None
    son_cumle = ""

    yeni_dosya = not os.path.exists(LOG_DOSYASI)
    log = open(LOG_DOSYASI, "a", newline="", encoding="utf-8")
    yazici = csv.writer(log)
    if yeni_dosya:
        yazici.writerow(["zaman", "mod", "algilanan", "beklenen", "clahe", "parlaklik"])

    while True:
        ok, kare = kamera.read()
        if not ok:
            print("Kameradan goruntu alinamadi.")
            break
        kare = cv2.flip(kare, 1)    # ayna görüntüsü

        # 1) Ön işleme: karanlıksa CLAHE
        my_parlaklik = ec.parlaklik(kare)
        clahe_acik = clahe_modu == "acik" or (clahe_modu == "otomatik" and my_parlaklik < KARANLIK_ESIGI)
        if clahe_acik:
            kare = ec.clahe_uygula(kare)

        # 2) El noktalarını bul ve hareketi tanı
        sonuc = eller.process(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
        hareket = None
        if sonuc.multi_hand_landmarks:
            el = sonuc.multi_hand_landmarks[0]
            cizim.draw_landmarks(kare, el, mp.solutions.hands.HAND_CONNECTIONS)
            hareket = ec.hareketi_bul(el.landmark)

        # 3) Karar: söylenecek bir şey var mı?
        soylenecek, oran = karar.guncelle(hareket, time.time())
        if soylenecek:
            son_cumle = ec.cumle_bul(cumleler, mod, soylenecek)
            ses.soyle(son_cumle)
            yazici.writerow([datetime.now().isoformat(timespec="seconds"), mod, soylenecek,
                             beklenen if test_modu else "", int(clahe_acik), round(my_parlaklik, 1)])
            log.flush()

        # 4) Arayüz
        yukseklik, genislik = kare.shape[:2]
        if hareket:
            cv2.rectangle(kare, (20, 60), (20 + int(300 * oran), 80), (0, 200, 0), -1)
            cv2.rectangle(kare, (20, 60), (320, 80), (255, 255, 255), 2)
        cv2.rectangle(kare, (0, yukseklik - 75), (genislik, yukseklik), (0, 0, 0), -1)

        ust_yazi = f"Mod: {mod.upper()}   CLAHE: {clahe_modu} ({'açık' if clahe_acik else 'kapalı'})"
        if test_modu:
            ust_yazi += f"   TEST - beklenen: {beklenen or '-'}"
        yazilar = [(ust_yazi, (20, 15), FONT_KUCUK, (255, 255, 0))]
        for i, satir in enumerate(satirlara_bol(son_cumle, FONT_BUYUK, genislik - 40)[:2]):
            yazilar.append((satir, (20, yukseklik - 70 + i * 32), FONT_BUYUK, (255, 255, 255)))
        if hareket:
            yazilar.append((ETIKET[hareket], (340, 52), FONT_KUCUK, (0, 255, 0)))
        kare = yazilari_ciz(kare, yazilar)

        cv2.imshow("ElSoz", kare)

        # 5) Tuşlar
        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        if ord("1") <= tus <= ord("5"):
            mod = ec.MODLAR[tus - ord("1")]
        elif tus == ord("c"):
            clahe_modu = {"otomatik": "acik", "acik": "kapali", "kapali": "otomatik"}[clahe_modu]
        elif tus == ord("t"):
            test_modu, beklenen = not test_modu, None
        elif test_modu and chr(tus) in TEST_TUSLARI:
            beklenen = TEST_TUSLARI[chr(tus)]

    log.close()
    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
