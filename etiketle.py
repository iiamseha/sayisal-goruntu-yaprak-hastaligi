"""
Elle hastalik maskesi etiketleme araci (H2 referans maskeleri).

Kullanim:  python etiketle.py                          (etiketleme/ klasoru)
           python etiketle.py --klasor etiketleme_test  (final test kumesi)

Kontroller:
  Sol tus basili + surukle : hastalikli bolgeyi boya (kirmizi)
  Sag tus basili + surukle : sil
  Fare tekerlegi veya + / - : firca boyutu
  T : boyamayi gizle/goster (alttaki lekeleri gormek icin)
  Z : geri al          C : tumunu temizle
  S veya Enter : kaydet ve sonraki goruntu
  B : onceki goruntu   Q veya Esc : kaydet ve cik

Ipucu: Yapraktaki tum kahverengi, sari, siyah lekeleri ve kurumus dokulari boyayin.
Saglikli yesil doku, damarlar, golge ve arka plan boyanmaz.
Daha once kaydedilen maske varsa yuklenir, kaldiginiz yerden devam edersiniz.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

GDIR = Path("etiketleme/goruntuler")
MDIR = Path("etiketleme/maskeler")
OLCEK = 3
PENCERE = "Etiketleme"


def oku(yol, bayrak=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(yol), np.uint8), bayrak)


def yaz(yol, img):
    cv2.imencode(".png", img)[1].tofile(str(yol))


class Durum:
    def __init__(self):
        self.firca = 3
        self.goster = True
        self.ciziyor = 0  # 1: boya, -1: sil
        self.son = None
        self.fare = (0, 0)


def main():
    global GDIR, MDIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--klasor", default="etiketleme")
    k = Path(ap.parse_args().klasor)
    GDIR, MDIR = k / "goruntuler", k / "maskeler"
    dosyalar = sorted(GDIR.glob("*.png"))
    if not dosyalar:
        raise SystemExit("Goruntu yok. Once: python hafta2_hastalik.py secim")
    MDIR.mkdir(parents=True, exist_ok=True)
    d = Durum()
    i = 0
    # ilk etiketlenmemis goruntuden basla
    for k, g in enumerate(dosyalar):
        if not (MDIR / (g.stem + "_maske.png")).exists():
            i = k; break

    cv2.namedWindow(PENCERE, cv2.WINDOW_AUTOSIZE)

    while 0 <= i < len(dosyalar):
        g = dosyalar[i]
        mp = MDIR / (g.stem + "_maske.png")
        img = oku(g)
        h, w = img.shape[:2]
        maske = oku(mp, cv2.IMREAD_GRAYSCALE) if mp.exists() else np.zeros((h, w), np.uint8)
        maske = (maske > 127).astype(np.uint8) * 255
        gecmis = [maske.copy()]

        def boya(x, y):
            px, py = x // OLCEK, y // OLCEK
            renk = 255 if d.ciziyor > 0 else 0
            if d.son is not None:
                cv2.line(maske, d.son, (px, py), renk, thickness=2 * d.firca + 1)
            cv2.circle(maske, (px, py), d.firca, renk, -1)
            d.son = (px, py)

        def fare(olay, x, y, bayrak, _):
            d.fare = (x, y)
            if olay in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
                gecmis.append(maske.copy())
                if len(gecmis) > 30: gecmis.pop(0)
                d.ciziyor = 1 if olay == cv2.EVENT_LBUTTONDOWN else -1
                d.son = None
                boya(x, y)
            elif olay == cv2.EVENT_MOUSEMOVE and d.ciziyor:
                boya(x, y)
            elif olay in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
                d.ciziyor = 0; d.son = None
            elif olay == cv2.EVENT_MOUSEWHEEL:
                d.firca = int(np.clip(d.firca + (1 if cv2.getMouseWheelDelta(bayrak) > 0 else -1), 1, 25))

        cv2.setMouseCallback(PENCERE, fare)
        sinif = g.name.split("@")[0]
        sonraki = None
        while sonraki is None:
            buyuk = cv2.resize(img, (w * OLCEK, h * OLCEK), interpolation=cv2.INTER_NEAREST)
            if d.goster:
                mb = cv2.resize(maske, (w * OLCEK, h * OLCEK), interpolation=cv2.INTER_NEAREST) > 0
                buyuk[mb] = (0.45 * buyuk[mb] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
            cv2.circle(buyuk, d.fare, d.firca * OLCEK, (255, 255, 0), 1)
            ust = np.zeros((48, buyuk.shape[1], 3), np.uint8)
            oran = 100.0 * (maske > 0).sum() / (h * w)
            cv2.putText(ust, f"{i+1}/{len(dosyalar)}  {sinif[:34]}  firca={d.firca}  boyali=%{oran:.1f}",
                        (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(ust, "Sol:boya Sag:sil Teker/+-:firca T:goster Z:geri C:temizle S:kaydet B:onceki Q:cik",
                        (8, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 220, 255), 1, cv2.LINE_AA)
            cv2.imshow(PENCERE, np.vstack([ust, buyuk]))
            tus = cv2.waitKey(15) & 0xFF
            if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
                yaz(mp, maske); print("Pencere kapatildi, kaydedildi."); return
            if tus in (ord("+"), ord("=")): d.firca = min(25, d.firca + 1)
            elif tus in (ord("-"), ord("_")): d.firca = max(1, d.firca - 1)
            elif tus in (ord("t"), ord("T")): d.goster = not d.goster
            elif tus in (ord("z"), ord("Z")) and len(gecmis) > 1: maske[:] = gecmis.pop()
            elif tus in (ord("c"), ord("C")): gecmis.append(maske.copy()); maske[:] = 0
            elif tus in (ord("s"), ord("S"), 13): yaz(mp, maske); sonraki = i + 1
            elif tus in (ord("b"), ord("B")): yaz(mp, maske); sonraki = max(0, i - 1)
            elif tus in (ord("q"), ord("Q"), 27): yaz(mp, maske); sonraki = -1
        print(f"Kaydedildi: {mp.name}")
        i = sonraki

    cv2.destroyAllWindows()
    bitmis = len(list(MDIR.glob("*_maske.png")))
    print(f"Etiketlenen: {bitmis}/{len(dosyalar)}")
    if bitmis >= len(dosyalar):
        print("Hepsi tamam!")


if __name__ == "__main__":
    main()
