"""
Tek bir yaprak fotografini analiz eden demo.

Kullanim:
  python demo.py yaprak.jpg                 -> yaprak_sonuc.png
  python demo.py klasor/                    -> klasordeki tum goruntuler, ozet.csv ile

Cikti goruntusu: kirmizi = lezyon (leke / kurumus doku), sari = kloroz (yaygin sararma),
mavi cizgi = yaprak siniri. Ustte lezyon orani, kloroz orani, leke sayisi, siddet duzeyi
ve saglikli/hastalikli karari yazar.
"""
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from hafta1_yaprak_maskesi import oku
from final_yontem import hastalik_v3

KARAR_ESIGI = 1.195   # final_degerlendirme.py h3: gelistirme kumesinde (H1 listesi, 100 goruntu) secilen esik (%)


def analiz(yol, esik=KARAR_ESIGI):
    bgr = oku(yol)
    if bgr is None:
        raise ValueError(f"Okunamadi: {yol}")
    t0 = time.perf_counter()
    r = hastalik_v3(bgr)
    ms = (time.perf_counter() - t0) * 1000
    o = bgr.copy()
    for m, renk in ((r["kloroz"], (0, 220, 255)), (r["lezyon"], (0, 0, 255))):
        s = m > 0
        o[s] = (0.4 * o[s] + 0.6 * np.array(renk)).astype(np.uint8)
    cs, _ = cv2.findContours(r["yaprak"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(o, cs, -1, (255, 160, 0), 1)
    karar = "HASTALIKLI" if r["lezyon_oran"] >= esik else "SAGLIKLI"
    if karar == "SAGLIKLI":
        r["siddet"] = "yok"
    olcek = 2
    buyuk = cv2.resize(np.hstack([bgr, o]), None, fx=olcek, fy=olcek, interpolation=cv2.INTER_NEAREST)
    bant = np.full((70, buyuk.shape[1], 3), 32, np.uint8)
    renk = (80, 80, 255) if karar == "HASTALIKLI" else (120, 220, 120)
    cv2.putText(bant, karar, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, renk, 2, cv2.LINE_AA)
    cv2.putText(bant, f"Lezyon %{r['lezyon_oran']:.1f} | Kloroz %{r['kloroz_oran']:.1f} | "
                      f"Leke {r['leke']} | Siddet: {r['siddet']} | {ms:.0f} ms",
                (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    cikti = Path(yol).with_name(Path(yol).stem + "_sonuc.png")
    cv2.imencode(".png", np.vstack([bant, buyuk]))[1].tofile(str(cikti))
    return {"dosya": Path(yol).name, "karar": karar, "lezyon_orani": round(r["lezyon_oran"], 2),
            "kloroz_orani": round(r["kloroz_oran"], 2), "leke": r["leke"], "siddet": r["siddet"],
            "sure_ms": round(ms, 1), "cikti": cikti.name}


def main():
    if len(sys.argv) < 2:
        print(__doc__); return
    p = Path(sys.argv[1])
    dosyalar = ([x for x in sorted(p.iterdir()) if x.suffix.lower() in (".jpg", ".jpeg", ".png")
                 and not x.stem.endswith("_sonuc")] if p.is_dir() else [p])
    sat = []
    for d in dosyalar:
        s = analiz(d)
        sat.append(s)
        print(f"{s['dosya']}: {s['karar']} | lezyon %{s['lezyon_orani']} | kloroz %{s['kloroz_orani']} "
              f"| {s['leke']} leke | {s['siddet']} -> {s['cikti']}")
    if p.is_dir() and sat:
        with open(p / "ozet.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(sat[0]), delimiter=";")
            w.writeheader(); w.writerows(sat)


if __name__ == "__main__":
    main()
