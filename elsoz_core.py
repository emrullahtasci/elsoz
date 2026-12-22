import json
import math

import cv2
import numpy as np

HAREKETLER = [
    "acik_avuc",
    "basparmak_yukari",
    "basparmak_asagi",
    "serce",
    "telefon",
    "isaret",
    "zafer",
    "yumruk",
    "acil",
]
EL_HAREKETLERI = ["el_sallama", "iki_el_havada", "iki_el_yanakta", "iki_yumruk"]

YUZ_HAREKETLERI = [
    "bas_evet",
    "bas_hayir",
    "el_agiz",
    "su_icmek",
    "el_burun",
    "el_goz",
    "el_alin",
    "el_sac",
    "el_bogaz",
    "el_karin",
    "el_kasik",
    "iki_goz_kapatma",
    "el_kulak",
    "telefon_kulakta",
    "esneme",
    "goz_kapali",
    "kas_kalkik",
    "gulumseme",
    "mutsuz",
    "dudak_buzme",
]


def cumleleri_yukle(yol="cumleler.json"):
    with open(yol, encoding="utf-8") as dosya:
        return json.load(dosya)


def cumle_bul(cumleler, hareket):
    return cumleler.get(hareket)


def parlaklik(bgr_img):
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def clahe_uygula(bgr_img, clip_limit=2.0, grid=(8, 8)):
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l_kanal, a_kanal, b_kanal = cv2.split(lab)
    my_clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid)
    l_kanal = my_clahe.apply(l_kanal)
    return cv2.cvtColor(cv2.merge((l_kanal, a_kanal, b_kanal)), cv2.COLOR_LAB2BGR)


def ten_maskesi(bgr_img):
    ycrcb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)
    alt = np.array([0, 133, 77], dtype=np.uint8)
    ust = np.array([255, 173, 127], dtype=np.uint8)
    return cv2.inRange(ycrcb, alt, ust)


def maske_temizle(maske, kernel_boyutu=5):
    my_kernel = np.ones((kernel_boyutu, kernel_boyutu), dtype=np.uint8)
    acilmis = cv2.morphologyEx(maske, cv2.MORPH_OPEN, my_kernel)
    kapanmis = cv2.morphologyEx(acilmis, cv2.MORPH_CLOSE, my_kernel)
    return acilmis, kapanmis


def el_kutusu(landmarks, genislik, yukseklik, pay=25):
    xs = [int(n.x * genislik) for n in landmarks]
    ys = [int(n.y * yukseklik) for n in landmarks]
    x1, y1 = max(min(xs) - pay, 0), max(min(ys) - pay, 0)
    x2, y2 = min(max(xs) + pay, genislik), min(max(ys) + pay, yukseklik)
    return x1, y1, x2, y2


PARMAK_ACI_ESIGI = 150
BAS_ACI_ESIGI = 145
BAS_UZAKLIK_ORANI = 0.4
BAS_DIKEY_ORANI = 0.25

PARMAKLAR = {
    "isaret": (5, 6, 7, 8),
    "orta": (9, 10, 11, 12),
    "yuzuk": (13, 14, 15, 16),
    "serce": (17, 18, 19, 20),
}


def mesafe(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def aci(a, b, c):
    v1 = np.array([a.x - b.x, a.y - b.y, a.z - b.z])
    v2 = np.array([c.x - b.x, c.y - b.y, c.z - b.z])
    kosinus = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return math.degrees(math.acos(np.clip(kosinus, -1.0, 1.0)))


def parmak_acilari(n):
    acilar = {ad: aci(n[mcp], n[pip], n[dip]) for ad, (mcp, pip, dip, uc) in PARMAKLAR.items()}
    acilar["bas"] = aci(n[2], n[3], n[4])
    return acilar


def parmak_durumu(n):
    acilar = parmak_acilari(n)
    acik = {ad: acilar[ad] > PARMAK_ACI_ESIGI for ad in PARMAKLAR}

    el_boyu = mesafe(n[0], n[9])
    acik["bas"] = (
        acilar["bas"] > BAS_ACI_ESIGI
        and mesafe(n[4], n[5]) > BAS_UZAKLIK_ORANI * el_boyu
        and mesafe(n[4], n[17]) > mesafe(n[3], n[17])
    )
    return acik


def hareketi_bul(n):
    p = parmak_durumu(n)
    isaret, orta, yuzuk, serce = p["isaret"], p["orta"], p["yuzuk"], p["serce"]

    if isaret and orta and yuzuk and serce:
        return "acik_avuc"

    if not (isaret or orta or yuzuk or serce):
        if not p["bas"]:
            return "yumruk"
        dx, dy = n[4].x - n[2].x, n[4].y - n[2].y
        el_boyu = mesafe(n[0], n[9])
        if abs(dy) > abs(dx) and abs(dy) > BAS_DIKEY_ORANI * el_boyu:
            return "basparmak_yukari" if dy < 0 else "basparmak_asagi"
        return None

    if serce and not isaret and not orta and not yuzuk:
        return "telefon" if p["bas"] else "serce"
    if isaret and not orta and not yuzuk and serce:
        return "acil"
    if isaret and not orta and not yuzuk and not serce:
        return "isaret"
    if isaret and orta and not yuzuk and not serce:
        return "zafer"
    return None


class KararMantigi:
    def __init__(self, tutma_suresi=0.8, bekleme_suresi=2.5):
        self.tutma_suresi = tutma_suresi
        self.bekleme_suresi = bekleme_suresi
        self.aday = None
        self.baslangic = 0.0
        self.soylendi = False
        self.son_soyleme = float("-inf")

    def guncelle(self, hareket, simdi):
        if hareket != self.aday:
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

    def anlik(self, simdi):
        if simdi - self.son_soyleme >= self.bekleme_suresi:
            self.son_soyleme = simdi
            return True
        return False


YUZ = {
    "burun": 1,
    "alin_ust": 10,
    "alin": 151,
    "cene": 152,
    "ust_dudak": 13,
    "alt_dudak": 14,
    "agiz_sol": 61,
    "agiz_sag": 291,
    "goz_dis_1": 33,
    "goz_dis_2": 263,
    "kulak_sol": 234,
    "kulak_sag": 454,
    "kas_1": 105,
    "kas_2": 334,
    "goz_ust_1": 159,
    "goz_ust_2": 386,
    "yanak_1": 50,
    "yanak_2": 280,
    "burun_koku": 168,
    "goz_ic_1": 133,
    "goz_ic_2": 362,
}
GOZ_1 = [33, 160, 158, 133, 153, 144]
GOZ_2 = [362, 385, 387, 263, 373, 380]

BAS_DIKEY_DERECE = 10
BAS_YATAY_DERECE = 15
BAS_MAX_SURE = 1.0
BOLGE_ESIGI = 0.30
KARIN_ESIGI = 0.80
KARIN_UZAKLIGI = 1.5
KASIK_UZAKLIGI = 2.6
KASIK_ESIGI = 0.5
IKI_GOZ_ESIGI = 0.25
ESNEME_ESIGI = 0.60
GOZ_KAPALI_ORANI = 0.55
KAS_ORANI = 1.25
GULUMSEME_ORANI = 1.15
BUZME_ORANI = 0.80
MUTSUZ_ESIGI = 0.05
IFADE_MAX_BAS_DERECE = 15
OGRENME_SURESI = 2.0

BOLGE_HAREKET = {
    "agiz": "el_agiz",
    "burun": "el_burun",
    "alin": "el_alin",
    "goz_1": "el_goz",
    "goz_2": "el_goz",
    "sac": "el_sac",
    "bogaz": "el_bogaz",
    "karin": "el_karin",
    "kasik": "el_kasik",
    "kulak_sol": "el_kulak",
    "kulak_sag": "el_kulak",
}

MODEL_3B = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -170.0, 70.0),
        (-225.0, -170.0, 135.0),
        (225.0, -170.0, 135.0),
        (-90.0, -165.0, 115.0),
        (90.0, -165.0, 115.0),
        (0.0, -320.0, 110.0),
    ],
    dtype=np.float64,
)


def bas_acilari(noktalar_2b, genislik, yukseklik):
    kamera = np.array(
        [[genislik, 0, genislik / 2], [0, genislik, yukseklik / 2], [0, 0, 1]], dtype=np.float64
    )
    ok, rvec, _ = cv2.solvePnP(
        MODEL_3B, noktalar_2b.astype(np.float64), kamera, np.zeros(4), flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    egim = math.degrees(math.atan2(R[2, 1], R[2, 2]))
    yon = math.degrees(math.asin(-np.clip(R[2, 0], -1.0, 1.0)))
    yatma = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return egim, yon, yatma


def goz_acikligi(px, goz):
    p1, p2, p3, p4, p5, p6 = (px(i) for i in goz)
    return (np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (
        2 * np.linalg.norm(p1 - p4) + 1e-6
    )


def yuz_olcumleri(f, genislik, yukseklik):
    def px(i):
        return np.array([f[i].x * genislik, f[i].y * yukseklik])

    def p(ad):
        return px(YUZ[ad])

    goz_a, goz_b = sorted([p("goz_dis_1"), p("goz_dis_2")], key=lambda v: v[0])
    ic_a, ic_b = sorted([p("goz_ic_1"), p("goz_ic_2")], key=lambda v: v[0])
    agiz_a, agiz_b = sorted([p("agiz_sol"), p("agiz_sag")], key=lambda v: v[0])
    noktalar_2b = np.array([p("burun"), p("burun_koku"), goz_a, goz_b, ic_a, ic_b, p("alin")])
    acilar = bas_acilari(noktalar_2b, genislik, yukseklik) or (0.0, 0.0, 0.0)

    goz_mesafesi = np.linalg.norm(goz_b - goz_a) + 1e-6
    agiz_genisligi = np.linalg.norm(agiz_b - agiz_a) + 1e-6
    kas = (
        (np.linalg.norm(p("kas_1") - p("goz_ust_1")) + np.linalg.norm(p("kas_2") - p("goz_ust_2")))
        / 2
        / goz_mesafesi
    )

    return {
        "egim": acilar[0],
        "yon": acilar[1],
        "yatma": acilar[2],
        "goz": (goz_acikligi(px, GOZ_1) + goz_acikligi(px, GOZ_2)) / 2,
        "kas": kas,
        "agiz_genisligi": agiz_genisligi / goz_mesafesi,
        "agiz_kose": ((agiz_a[1] + agiz_b[1]) / 2 - (p("ust_dudak")[1] + p("alt_dudak")[1]) / 2)
        / goz_mesafesi,
        "agiz_acikligi": np.linalg.norm(p("ust_dudak") - p("alt_dudak")) / agiz_genisligi,
        "yuz_genisligi": np.linalg.norm(p("kulak_sol") - p("kulak_sag")) + 1e-6,
        "noktalar": {
            "agiz": (p("ust_dudak") + p("alt_dudak")) / 2,
            "burun": p("burun"),
            "alin": p("alin"),
            "goz_1": np.mean([px(i) for i in GOZ_1], axis=0),
            "goz_2": np.mean([px(i) for i in GOZ_2], axis=0),
            "sac": p("alin_ust") + (p("alin_ust") - p("burun")) * 0.35,
            "bogaz": p("cene") + (p("cene") - p("burun")) * 0.5,
            "karin": p("cene") + (p("cene") - p("alin_ust")) * KARIN_UZAKLIGI,
            "kasik": p("cene") + (p("cene") - p("alin_ust")) * KASIK_UZAKLIGI,
            "kulak_sol": p("kulak_sol"),
            "kulak_sag": p("kulak_sag"),
        },
        "yanaklar": [p("yanak_1"), p("yanak_2")],
        "alin_ust_y": p("alin_ust")[1],
    }


def el_yuz_bolgesi(el, olcum, genislik, yukseklik):
    if hareketi_bul(el) in ("basparmak_yukari", "basparmak_asagi"):
        return None, float("inf")
    uclar = [np.array([el[i].x * genislik, el[i].y * yukseklik]) for i in (4, 8, 12)]

    el_noktalari = [np.array([n.x * genislik, n.y * yukseklik]) for n in el]
    yg = olcum["yuz_genisligi"]
    d1 = min(np.linalg.norm(q - olcum["noktalar"]["goz_1"]) for q in el_noktalari) / yg
    d2 = min(np.linalg.norm(q - olcum["noktalar"]["goz_2"]) for q in el_noktalari) / yg
    goz_y = (olcum["noktalar"]["goz_1"][1] + olcum["noktalar"]["goz_2"][1]) / 2
    yon_x = abs(el[12].x - el[0].x) * genislik
    yon_y = abs(el[12].y - el[0].y) * yukseklik
    avuc_y = el[9].y * yukseklik
    if (
        d1 < IKI_GOZ_ESIGI
        and d2 < IKI_GOZ_ESIGI
        and yon_x > yon_y
        and abs(avuc_y - goz_y) < 0.2 * yg
    ):
        return "iki_goz_kapatma", max(d1, d2)

    en_yakin, en_kisa, en_oran = None, float("inf"), float("inf")
    for bolge, nokta in olcum["noktalar"].items():
        esik = BOLGE_ESIGI
        if bolge == "karin":
            if not dort_parmak_acik(el):
                continue
            esik = KARIN_ESIGI
        elif bolge == "kasik":
            if hareketi_bul(el) not in ("isaret", "acik_avuc"):
                continue
            esik = KASIK_ESIGI
        uzaklik = min(np.linalg.norm(uc - nokta) for uc in uclar) / olcum["yuz_genisligi"]
        if uzaklik / esik < en_oran:
            en_yakin, en_kisa, en_oran = bolge, uzaklik, uzaklik / esik
    if en_oran < 1.0:
        hareket = BOLGE_HAREKET[en_yakin]
        if hareketi_bul(el) == "telefon":
            hareket = {"el_agiz": "su_icmek", "el_kulak": "telefon_kulakta"}.get(hareket, hareket)
        return hareket, en_kisa
    return None, en_kisa


SALLAMA_GENLIK = 0.6
SALLAMA_SURE = 1.5
IKI_EL_YAKINLIK = 0.6
YANAK_YAKINLIK = 0.6


def el_boyu_px(el, genislik, yukseklik):
    return math.hypot((el[0].x - el[9].x) * genislik, (el[0].y - el[9].y) * yukseklik) + 1e-6


def parmaklar_yukari(el, genislik, yukseklik):
    return (el[0].y - el[12].y) * yukseklik > 0.5 * el_boyu_px(el, genislik, yukseklik)


def dort_parmak_acik(el):
    p = parmak_durumu(el)
    return p["isaret"] and p["orta"] and p["yuzuk"] and p["serce"]


def iki_el_havada(el1, el2, olcum, genislik, yukseklik):
    if olcum is not None:
        uc_sinir, bilek_sinir = olcum["alin_ust_y"], olcum["noktalar"]["burun"][1]
    else:
        uc_sinir, bilek_sinir = 0.25 * yukseklik, 0.5 * yukseklik
    return all(
        dort_parmak_acik(e) and e[12].y * yukseklik < uc_sinir and e[0].y * yukseklik < bilek_sinir
        for e in (el1, el2)
    )


def iki_el_yanakta(el1, el2, olcum, genislik, yukseklik):
    if olcum is None:
        return False
    m1 = np.array([el1[9].x * genislik, el1[9].y * yukseklik])
    m2 = np.array([el2[9].x * genislik, el2[9].y * yukseklik])
    yg = olcum["yuz_genisligi"]
    orta = (m1 + m2) / 2
    yanaga = min(np.linalg.norm(orta - y) for y in olcum["yanaklar"])
    return np.linalg.norm(m1 - m2) < IKI_EL_YAKINLIK * yg and yanaga < YANAK_YAKINLIK * yg


def iki_yumruk(el1, el2, olcum, genislik, yukseklik):
    if hareketi_bul(el1) != "yumruk" or hareketi_bul(el2) != "yumruk":
        return False
    olcek = olcum["yuz_genisligi"] if olcum is not None else 0.25 * genislik
    dx = abs(el1[9].x - el2[9].x) * genislik
    dy = abs(el1[9].y - el2[9].y) * yukseklik
    return 0.5 * olcek < dx < 3.0 * olcek and dy < 0.6 * olcek


class ElSallama:
    def __init__(self):
        self.sifirla()

    def sifirla(self):
        self.ekstrem = None
        self.yon = 0
        self.degisimler = []

    def hareketli_mi(self, simdi):
        return any(simdi - t <= 0.8 for t in self.degisimler)

    def guncelle(self, el, genislik, yukseklik, simdi):
        if not dort_parmak_acik(el):
            self.sifirla()
            return None
        x = el[0].x * genislik
        esik = SALLAMA_GENLIK * el_boyu_px(el, genislik, yukseklik)
        if self.ekstrem is None:
            self.ekstrem = x
        elif self.yon == 0:
            if abs(x - self.ekstrem) > esik:
                self.yon = 1 if x > self.ekstrem else -1
                self.ekstrem = x
                self.degisimler.append(simdi)
        elif (x - self.ekstrem) * self.yon > 0:
            self.ekstrem = x
        elif abs(x - self.ekstrem) > esik:
            self.yon = -self.yon
            self.ekstrem = x
            self.degisimler.append(simdi)

        self.degisimler = [t for t in self.degisimler if simdi - t <= SALLAMA_SURE]
        if len(self.degisimler) >= 3:
            self.sifirla()
            return "el_sallama"
        return None


class BasHareketi:
    def __init__(self):
        self.taban_egim = None
        self.taban_yon = None
        self.durum = "bos"
        self.t0 = 0.0
        self.yon_degisimleri = []

    def guncelle(self, egim, yon, simdi):
        if self.taban_egim is None:
            self.taban_egim, self.taban_yon = egim, yon
            return None

        de = egim - self.taban_egim
        dy = yon - self.taban_yon
        olay = None

        if self.durum == "bos":
            if de > BAS_DIKEY_DERECE:
                self.durum, self.t0 = "asagi", simdi
            elif de < -BAS_DIKEY_DERECE:
                self.durum, self.t0 = "yukari", simdi
            else:
                if abs(dy) > BAS_YATAY_DERECE:
                    isaret = 1 if dy > 0 else -1
                    if not self.yon_degisimleri or self.yon_degisimleri[-1][1] != isaret:
                        self.yon_degisimleri.append((simdi, isaret))
                self.yon_degisimleri = [(t, i) for t, i in self.yon_degisimleri if simdi - t <= 1.2]
                if len(self.yon_degisimleri) >= 2:
                    self.yon_degisimleri = []
                    olay = "bas_hayir"
                elif abs(de) < BAS_DIKEY_DERECE / 2 and abs(dy) < BAS_YATAY_DERECE / 2:
                    self.taban_egim += 0.05 * (egim - self.taban_egim)
                    self.taban_yon += 0.05 * (yon - self.taban_yon)
        else:
            gecen = simdi - self.t0
            if abs(de) < BAS_DIKEY_DERECE / 2:
                if gecen <= BAS_MAX_SURE:
                    olay = "bas_evet" if self.durum == "asagi" else "bas_hayir"
                self.durum = "bos"
            elif gecen > BAS_MAX_SURE:
                self.taban_egim, self.taban_yon = egim, yon
                self.durum = "bos"
        return olay


class YuzIfadesi:
    def __init__(self):
        self.sifirla()

    def sifirla(self):
        self.ornekler = []
        self.baslangic = None
        self.taban = None

    def ogreniyor_mu(self):
        return self.taban is None

    def oranlar(self, olcum):
        if self.taban is None:
            return None
        sonuc = {k: olcum[k] / self.taban[k] for k in ("goz", "kas", "agiz_genisligi")}
        sonuc["kose_farki"] = olcum["agiz_kose"] - self.taban["agiz_kose"]
        return sonuc

    def guncelle(self, olcum, simdi, taban_egim=0.0):
        if (
            abs(olcum["yon"]) > IFADE_MAX_BAS_DERECE
            or abs(olcum["egim"] - taban_egim) > IFADE_MAX_BAS_DERECE
        ):
            return None

        if self.taban is None:
            if self.baslangic is None:
                self.baslangic = simdi
            self.ornekler.append(
                (olcum["goz"], olcum["kas"], olcum["agiz_genisligi"], olcum["agiz_kose"])
            )
            if simdi - self.baslangic >= OGRENME_SURESI and len(self.ornekler) >= 10:
                orta = np.median(np.array(self.ornekler), axis=0)
                self.taban = {
                    "goz": orta[0],
                    "kas": orta[1],
                    "agiz_genisligi": orta[2],
                    "agiz_kose": orta[3],
                }
            return None

        if olcum["agiz_acikligi"] > ESNEME_ESIGI:
            return "esneme"
        o = self.oranlar(olcum)
        if o["goz"] < GOZ_KAPALI_ORANI:
            return "goz_kapali"
        if o["kas"] > KAS_ORANI:
            return "kas_kalkik"
        if olcum["agiz_acikligi"] < ESNEME_ESIGI * 0.5:
            if o["agiz_genisligi"] > GULUMSEME_ORANI:
                return "gulumseme"
            if o["agiz_genisligi"] < BUZME_ORANI:
                return "dudak_buzme"
            if o["kose_farki"] > MUTSUZ_ESIGI:
                return "mutsuz"
        return None
