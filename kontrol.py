import shutil
import subprocess
import sys


def sonuc(ad, ok, cozum=""):
    print(f"[{'TAMAM' if ok else 'SORUN'}] {ad}")
    if not ok and cozum:
        print(f"        -> {cozum}")
    return ok


def main():
    hepsi = True

    surum = sys.version_info
    hepsi &= sonuc(
        f"Python {surum.major}.{surum.minor}",
        (surum.major, surum.minor) == (3, 10),
        "conda create --name elsoz python=3.10 -y && conda activate elsoz",
    )

    try:
        import cv2

        hepsi &= sonuc(f"OpenCV {cv2.__version__}", True)
    except ImportError:
        hepsi &= sonuc("OpenCV", False, "pip install -r requirements.txt")
        cv2 = None

    try:
        import mediapipe as mp

        hepsi &= sonuc(
            f"MediaPipe {mp.__version__} (el modulu)",
            hasattr(mp, "solutions"),
            "pip install mediapipe==0.10.21",
        )
    except ImportError:
        hepsi &= sonuc("MediaPipe", False, "pip install -r requirements.txt")

    try:
        import elsoz_core as ec

        ec.cumleleri_yukle()
        hepsi &= sonuc("elsoz_core.py ve cumleler.json", True)
    except Exception as hata:
        hepsi &= sonuc(
            "elsoz_core.py ve cumleler.json", False, f"Bu klasorde mi calistiriyorsun? ({hata})"
        )

    if cv2 is not None:
        kamera = cv2.VideoCapture(0)
        ok, _ = kamera.read()
        kamera.release()
        hepsi &= sonuc(
            "Kamera",
            ok,
            "Kamera izni ver: Sistem Ayarlari -> Gizlilik ve Guvenlik -> Kamera -> Terminal",
        )

    if sys.platform == "darwin":
        ses_var = False
        if shutil.which("say"):
            liste = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
            ses_var = "Yelda" in liste
        hepsi &= sonuc(
            "Turkce ses (Yelda)",
            ses_var,
            "Sistem Ayarlari -> Erisilebilirlik -> Sesli Icerik -> Sesleri Yonet -> Turkce -> Yelda",
        )
    else:
        try:
            import pyttsx3

            sesler = pyttsx3.init().getProperty("voices")
            tr = any(
                "turk" in (s.id + str(s.name)).lower() or "tr-tr" in s.id.lower() for s in sesler
            )
            hepsi &= sonuc(
                "Turkce ses", tr, "Ayarlar -> Saat ve dil -> Konusma -> Turkce ses paketi ekle"
            )
        except Exception:
            hepsi &= sonuc("Seslendirme (pyttsx3)", False, "pip install pyttsx3")

    print("-" * 50)
    print(
        "Her sey hazir: python elsoz_canli.py"
        if hepsi
        else "Yukaridaki sorunlari cozup tekrar calistir."
    )


if __name__ == "__main__":
    main()
