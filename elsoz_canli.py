"""
ElSöz - Canlı uygulama.
Kameradaki el ve yüz hareketlerini tanır, ilgili Türkçe cümleyi sesli okur
ve ekranın altında büyük yazıyla gösterir.

Çalıştırma:  python elsoz_canli.py

Açılışta 2 saniye kameraya normal (nötr yüzle) bak: sistem yüzünü öğrenir.

Hareketler (doğal, herkesin anlayacağı hareketler):
    Baş   : aşağı sallamak -> evet | yukarı kaldırmak ("cık") ya da sağa-sola sallamak -> hayır
    Yüz   : gözleri kapatmak -> yorgunum | kaş kaldırmak -> anlamadım | gülümsemek -> teşekkür ederim
            dudak köşeleri aşağı (mutsuz) -> üzgünüm | dudak büzmek -> seni seviyorum | esnemek -> uykum geldi
    El-yüz: eli ağıza -> acıktım | başparmak ağızda + serçe açık -> su | buruna -> kötü koku
            bir gözü göstermek -> tabletten video | elle iki gözü kapatmak -> uykum var | alına -> başım ağrıyor | saça -> berbere gitmek
            boğaza -> boğazımda bir şey kaldı, yardım et | karna (avuç açık) -> karnım ağrıyor
            ayakta kasık bölgesini göstermek (işaret ya da avuç) -> tuvalet
            kulağa -> duyamadım | başparmak kulakta + serçe açık (telefon) -> ailemi ara
    El    : el sallamak -> bakar mısın | işaret parmağı (1) -> bir dakika | avuç karşıya -> dur
            serçe parmak -> tuvalet | yumruk -> oyun oynamak
            başparmak yukarı/aşağı -> evet/hayır
    İki el: iki el havada -> ACİL | iki el birleşik yanakta -> uykum geldi | iki yumruk (direksiyon) -> arabayla gezmek

Tuşlar (önce kamera penceresine bir kez tıkla, tuşlar Terminal'e değil pencereye gider):
    o : nötr yüzü yeniden öğren
    c : CLAHE modu (otomatik -> açık -> kapalı)
    d : ayrıntı satırlarını göster/gizle (parmak açıları, baş eğimi, ağız açıklığı, el-yüz uzaklığı)
    t : test modu aç/kapat (rapordaki ölçümler için)
    q : çıkış

Test modunda, hareketi yapmadan önce hangi hareketi yapacağını tuşla söylersin:
    v baş evet | x baş hayır | g göz kapalı | u kaş kalkık | l gülümseme | 7 mutsuz | p dudak büzme | s esneme
    m el ağızda | 1 su | b el burunda | 4 el gözde | z iki gözü kapatma | f el alında | 5 el saçta | 8 el boğazda | 9 el karında | r kasığı göstermek | k el kulakta | 2 telefon
    w el sallama | y işaret (bir dakika) | a avuç karşıya | 3 serçe | 6 yumruk | e başparmak yukarı | h başparmak aşağı
    i iki el havada | j iki el yanakta | 0 iki yumruk (araba)
    n hiçbir hareket yapmıyorum (yanlış tetiklenme testi)
Her tetiklenme log dosyasına "beklenen" ve "algılanan" hareketle birlikte yazılır.

Bir hareketi kapatmak için cumleler.json dosyasından o satırı silmen yeterli.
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
YUZ_SAKLAMA_SURESI = 1.5     # el yüzü kapatınca son yüz ölçümü bu kadar saniye kullanılır
LOG_DOSYASI = "elsoz_log.csv"

TEST_TUSLARI = {
    "v": "bas_evet", "x": "bas_hayir", "g": "goz_kapali", "u": "kas_kalkik", "l": "gulumseme", "7": "mutsuz",
    "p": "dudak_buzme", "s": "esneme",
    "m": "el_agiz", "1": "su_icmek", "b": "el_burun", "4": "el_goz", "z": "iki_goz_kapatma", "f": "el_alin", "5": "el_sac", "8": "el_bogaz", "9": "el_karin", "r": "el_kasik", "k": "el_kulak", "2": "telefon_kulakta",
    "w": "el_sallama", "y": "isaret", "a": "acik_avuc", "3": "serce", "6": "yumruk", "e": "basparmak_yukari", "h": "basparmak_asagi",
    "i": "iki_el_havada", "j": "iki_el_yanakta", "0": "iki_yumruk", "n": "yok",
}
YARDIM = "o yüzü öğren | c CLAHE | d ayrıntı | t test | q çıkış   (önce pencereye tıkla)"
TEST_YARDIM = ("v/x baş evet/hayır  g göz  u kaş  l gülüş  7 mutsuz  p büzme  s esneme  m ağız  1 su  b burun  4 el gözde  z iki göz  5 saç  8 boğaz  9 karın  r kasık  "
               "f alın  k kulak  2 telefon  w sallama  y bir dakika  a avuç  3 serçe  6 yumruk  e/h başparmak  "
               "i iki el havada  j yanak  0 araba  n yok")

PARMAK_AD = {"bas": "Baş", "isaret": "İşaret", "orta": "Orta", "yuzuk": "Yüzük", "serce": "Serçe"}
ETIKET = {
    "acik_avuc": "Açık avuç", "basparmak_yukari": "Başparmak yukarı", "basparmak_asagi": "Başparmak aşağı",
    "isaret": "İşaret (1)", "zafer": "Zafer", "yumruk": "Yumruk", "acil": "ACİL",
    "bas_evet": "Baş: evet", "bas_hayir": "Baş: hayır", "el_agiz": "El ağızda",
    "el_alin": "El alında", "el_kulak": "El kulakta", "esneme": "Esneme",
    "goz_kapali": "Gözler kapalı", "kas_kalkik": "Kaş kalkık", "gulumseme": "Gülümseme", "mutsuz": "Mutsuz",
    "dudak_buzme": "Dudak büzme", "serce": "Serçe parmak", "telefon": "Telefon işareti",
    "su_icmek": "İçmek işareti", "el_burun": "El burunda", "el_goz": "El gözde", "iki_goz_kapatma": "İki göz kapalı (el)", "el_sac": "El saçta", "el_bogaz": "EL BOĞAZDA", "el_karin": "El karında", "el_kasik": "Tuvalet (kasık)", "telefon_kulakta": "Telefon (kulakta)", "el_sallama": "El sallama",
    "iki_el_havada": "İKİ EL HAVADA", "iki_el_yanakta": "Eller yanakta", "iki_yumruk": "Direksiyon (iki yumruk)",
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
            try:
                import pyttsx3
                motor = pyttsx3.init()  # motor, kullanıldığı thread'de oluşturulmalı
            except Exception as hata:
                print(f"Ses motoru baslatilamadi ({hata}). Cumleler sadece ekranda gosterilecek.")
                return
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


FONT_BUYUK, FONT_KUCUK, FONT_MINI = font_yukle(26), font_yukle(20), font_yukle(15)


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
    eller = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=0.7,
                                     min_tracking_confidence=0.6)
    yuz_bulucu = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5,
                                                 min_tracking_confidence=0.5)
    cizim = mp.solutions.drawing_utils
    ses = Seslendirici()
    karar = ec.KararMantigi(tutma_suresi=0.8, bekleme_suresi=2.5)
    bas = ec.BasHareketi()
    ifade = ec.YuzIfadesi()
    sallama = ec.ElSallama()
    kamera = cv2.VideoCapture(0)

    clahe_modu = "otomatik"          # otomatik / acik / kapali
    test_modu = False
    ayrinti = True
    beklenen = None
    son_cumle = ""
    son_yuz, son_yuz_zamani = None, 0.0

    BASLIK = ["zaman", "algilanan", "beklenen", "clahe", "parlaklik"]
    if os.path.exists(LOG_DOSYASI):
        # Eski sürümün log'u farklı sütunlara sahipse karışmasın diye kenara al
        with open(LOG_DOSYASI, encoding="utf-8") as f:
            if f.readline().strip() != ",".join(BASLIK):
                os.replace(LOG_DOSYASI, "elsoz_log_eski.csv")
                print("Eski log dosyasi elsoz_log_eski.csv olarak saklandi.")
    yeni_dosya = not os.path.exists(LOG_DOSYASI)
    log = open(LOG_DOSYASI, "a", newline="", encoding="utf-8")
    yazici = csv.writer(log)
    if yeni_dosya:
        yazici.writerow(BASLIK)

    while True:
        ok, kare = kamera.read()
        if not ok:
            print("Kameradan goruntu alinamadi.")
            break
        kare = cv2.flip(kare, 1)    # ayna görüntüsü
        yukseklik, genislik = kare.shape[:2]
        simdi = time.time()

        # 1) Ön işleme: karanlıksa CLAHE
        my_parlaklik = ec.parlaklik(kare)
        clahe_acik = clahe_modu == "acik" or (clahe_modu == "otomatik" and my_parlaklik < KARANLIK_ESIGI)
        if clahe_acik:
            kare = ec.clahe_uygula(kare)
        rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)

        # 2) Eller: noktaları bul (en fazla 2 el)
        el_sonuc = eller.process(rgb)
        el_listesi = [e.landmark for e in (el_sonuc.multi_hand_landmarks or [])]
        for e in (el_sonuc.multi_hand_landmarks or []):
            cizim.draw_landmarks(kare, e, mp.solutions.hands.HAND_CONNECTIONS)
        el = el_listesi[0] if el_listesi else None
        el_satiri = "El bulunamadı"
        if el is not None:
            durum, acilar = ec.parmak_durumu(el), ec.parmak_acilari(el)
            el_satiri = (f"El sayısı: {len(el_listesi)}   " +
                         "  ".join(f"{PARMAK_AD[p]}:{'A' if durum[p] else 'K'} {acilar[p]:.0f}°"
                                   for p in ["bas", "isaret", "orta", "yuzuk", "serce"]))

        # 3) Yüz: noktaları bul, ölçümleri hesapla
        yuz_sonuc = yuz_bulucu.process(rgb)
        yuz_bu_karede = bool(yuz_sonuc.multi_face_landmarks)
        if yuz_bu_karede:
            son_yuz = ec.yuz_olcumleri(yuz_sonuc.multi_face_landmarks[0].landmark, genislik, yukseklik)
            son_yuz_zamani = simdi
        elif simdi - son_yuz_zamani > YUZ_SAKLAMA_SURESI:
            son_yuz = None

        # 4) Hangi hareket? Öncelik: iki el > el yüzde > el sallama > el şekli > yüz ifadesi
        hareket, anlik_olaylar = None, []
        bas_olayi = None
        bolge, uzaklik = (None, float("inf"))
        if son_yuz is not None:
            for e in el_listesi:                       # yüze en yakın el
                b, u = ec.el_yuz_bolgesi(e, son_yuz, genislik, yukseklik)
                if u < uzaklik:
                    bolge, uzaklik = b, u

        if len(el_listesi) == 2 and ec.iki_el_havada(el_listesi[0], el_listesi[1], son_yuz, genislik, yukseklik):
            hareket = "iki_el_havada"
        elif len(el_listesi) == 2 and ec.iki_el_yanakta(el_listesi[0], el_listesi[1], son_yuz, genislik, yukseklik):
            hareket = "iki_el_yanakta"
        elif len(el_listesi) == 2 and ec.iki_yumruk(el_listesi[0], el_listesi[1], son_yuz, genislik, yukseklik):
            hareket = "iki_yumruk"
        elif bolge:
            hareket = bolge
        elif el is not None:
            sallama_olayi = sallama.guncelle(el, genislik, yukseklik, simdi)
            if sallama_olayi:
                anlik_olaylar.append(sallama_olayi)
            for e in el_listesi:                       # cümlesi olan ilk el şekli
                sekil = ec.hareketi_bul(e)
                if sekil in cumleler:
                    hareket = sekil
                    break
            if hareket == "acik_avuc" and (sallama.hareketli_mi(simdi) or
                                           not ec.parmaklar_yukari(el, genislik, yukseklik)):
                hareket = None                         # sallanan ya da aşağı sarkan el "dur" değildir
        if el is None:
            sallama.sifirla()

        yuz_satiri = "Yüz bulunamadı: kameraya dön"
        if son_yuz is not None:
            # Yüz ifadesi: yüz bu karede net görünüyor ve el yüzde değilse
            yuz_ifadesi = None
            if yuz_bu_karede and bolge is None:
                taban_egim = bas.taban_egim if bas.taban_egim is not None else son_yuz["egim"]
                yuz_ifadesi = ifade.guncelle(son_yuz, simdi, taban_egim)
            if hareket is None:
                hareket = yuz_ifadesi

            # Baş hareketi: yüz net görünüyorsa, el yüzde değilse ve ağız açık değilse (esnerken baş geri gider)
            if yuz_bu_karede and bolge is None and son_yuz["agiz_acikligi"] < ec.ESNEME_ESIGI * 0.7:
                bas_olayi = bas.guncelle(son_yuz["egim"], son_yuz["yon"], simdi)

            for nokta in son_yuz["noktalar"].values():
                cv2.circle(kare, (int(nokta[0]), int(nokta[1])), 6, (0, 255, 255), 2)
            taban = bas.taban_egim if bas.taban_egim is not None else son_yuz["egim"]
            bas_yazi = f"Baş: eğim {son_yuz['egim'] - taban:+.0f}° yön {son_yuz['yon']:+.0f}°"
            oran = ifade.oranlar(son_yuz)
            if oran is None:
                yuz_satiri = f"{bas_yazi}   |   Nötr yüz öğreniliyor: kameraya normal bak..."
            else:
                yuz_satiri = (f"{bas_yazi}  Göz %{oran['goz']*100:.0f}  Kaş %{oran['kas']*100:.0f}  "
                              f"Ağız gen %{oran['agiz_genisligi']*100:.0f}  köşe {oran['kose_farki']:+.2f}  "
                              f"açık {son_yuz['agiz_acikligi']:.2f}  "
                              f"El-yüz {uzaklik:.2f}")

        if bas_olayi:
            anlik_olaylar.append(bas_olayi)

        # cumleler.json'da olmayan hareketler kapalı sayılır
        if hareket not in cumleler:
            hareket = None
        anlik_olaylar = [o for o in anlik_olaylar if o in cumleler]

        # 5) Karar: söylenecek bir şey var mı?
        soylenecekler = []
        tutulan, tutma_orani = karar.guncelle(hareket, simdi)
        if tutulan:
            soylenecekler.append(tutulan)
        for olay in anlik_olaylar:
            if karar.anlik(simdi):
                soylenecekler.append(olay)
        for h in soylenecekler:
            son_cumle = ec.cumle_bul(cumleler, h) or ""
            ses.soyle(son_cumle)
            yazici.writerow([datetime.now().isoformat(timespec="seconds"), h,
                             beklenen if test_modu else "", int(clahe_acik), round(my_parlaklik, 1)])
            log.flush()

        # 6) Arayüz
        if test_modu:
            alt_satirlar = [(t, (255, 150, 150)) for t in satirlara_bol(TEST_YARDIM, FONT_MINI, genislik - 30)]
        elif ayrinti:
            alt_satirlar = [(t, (150, 220, 255)) for t in satirlara_bol(yuz_satiri, FONT_MINI, genislik - 30)]
            alt_satirlar += [(t, (150, 255, 150)) for t in satirlara_bol(el_satiri, FONT_MINI, genislik - 30)]
        else:
            alt_satirlar = []
        ust_yukseklik = 62 + 22 * len(alt_satirlar) + (6 if alt_satirlar else 0)
        cv2.rectangle(kare, (0, 0), (genislik, ust_yukseklik), (0, 0, 0), -1)
        cv2.rectangle(kare, (0, yukseklik - 75), (genislik, yukseklik), (0, 0, 0), -1)
        if hareket:
            y0 = ust_yukseklik + 15
            cv2.rectangle(kare, (20, y0), (20 + int(300 * tutma_orani), y0 + 20), (0, 200, 0), -1)
            cv2.rectangle(kare, (20, y0), (320, y0 + 20), (255, 255, 255), 2)

        ust_yazi = f"ElSöz   CLAHE: {clahe_modu} ({'açık' if clahe_acik else 'kapalı'})"
        if test_modu:
            ust_yazi += f"   TEST - beklenen: {beklenen or '-'}"
        yazilar = [(ust_yazi, (15, 8), FONT_KUCUK, (255, 255, 0)),
                   (YARDIM, (15, 36), FONT_MINI, (200, 200, 200))]
        for i, (metin, renk) in enumerate(alt_satirlar):
            yazilar.append((metin, (15, 62 + 22 * i), FONT_MINI, renk))
        if hareket:
            yazilar.append((ETIKET[hareket], (340, ust_yukseklik + 11), FONT_KUCUK, (0, 255, 0)))
        for i, satir in enumerate(satirlara_bol(son_cumle, FONT_BUYUK, genislik - 40)[:2]):
            yazilar.append((satir, (20, yukseklik - 70 + i * 32), FONT_BUYUK, (255, 255, 255)))
        kare = yazilari_ciz(kare, yazilar)

        cv2.imshow("ElSoz", kare)

        # 7) Tuşlar
        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        if tus == ord("o"):
            ifade.sifirla()
            bas = ec.BasHareketi()
            sallama.sifirla()
        elif tus == ord("c"):
            clahe_modu = {"otomatik": "acik", "acik": "kapali", "kapali": "otomatik"}[clahe_modu]
        elif tus == ord("d"):
            ayrinti = not ayrinti
        elif tus == ord("t"):
            test_modu, beklenen = not test_modu, None
        elif test_modu and chr(tus) in TEST_TUSLARI:
            beklenen = TEST_TUSLARI[chr(tus)]

    log.close()
    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
