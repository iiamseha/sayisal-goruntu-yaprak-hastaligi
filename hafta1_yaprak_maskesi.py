"""
MYAZ351 - Sayisal Goruntu Isleme Projesi
Hafta 1 (H1): On isleme ve yaprak maskesinin otomatik cikarilmasi

Iki yontem vardir (--yontem):
  v1 (ilk deneme): HSV Doygunluk (S) kanalinda Otsu esikleme
  v2 (iyilestirilmis): Kenar piksellerinden arka plan rengi tahmini +
      L*a*b* uzayinda a*,b* (renk tonu) farki + Otsu esikleme.
      Parlaklik (L) kullanilmadigi icin golgeler ve koyu yaprak bolgeleri
      dogru ayrilir.

v1 adimlari:
  1) Gauss filtresi (gurultu azaltma)
  2) CLAHE (L*a*b* uzayinda L kanalina kontrast iyilestirme)
  3) HSV donusumu -> Doygunluk (S) kanali
  4) Otsu esikleme (esik degeri her goruntu icin otomatik)
  5) Morfolojik acma/kapama + en buyuk baglantili bilesen + delik doldurma
  6) PlantVillage "segmented" goruntuleriyle IoU / Dice karsilastirmasi

Kullanim (Windows, komut satiri):
  python hafta1_yaprak_maskesi.py --color "C:\\...\\plantvillage dataset\\color" ^
                                  --segmented "C:\\...\\plantvillage dataset\\segmented" ^
                                  --n 100 --out sonuclar_hafta1
"""
import argparse
import csv
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ----------------------------------------------------------------------------
# Goruntu isleme adimlari
# ----------------------------------------------------------------------------
def on_isleme(bgr):
    """Gauss filtresi + L kanalinda CLAHE."""
    blur = cv2.GaussianBlur(bgr, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L2 = clahe.apply(L)
    iyilestirilmis = cv2.cvtColor(cv2.merge([L2, a, b]), cv2.COLOR_LAB2BGR)
    return blur, iyilestirilmis


def en_buyuk_bilesen(mask):
    n, etiket, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    en_buyuk = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(etiket == en_buyuk, 255, 0).astype(np.uint8)


def delik_doldur(mask):
    """Disaridan flood-fill ile yaprak icindeki delikleri (or. beyaz lekeler) doldurur."""
    h, w = mask.shape
    pad = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff = pad.copy()
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(ff, ff_mask, (0, 0), 255)
    delikler = cv2.bitwise_not(ff)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, delikler)


def yaprak_maskesi(bgr):
    """Tum ara adimlari sozluk olarak dondurur."""
    blur, iyi = on_isleme(bgr)
    hsv = cv2.cvtColor(iyi, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1]
    otsu_esik, otsu = cv2.threshold(S, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = en_buyuk_bilesen(m)
    m = delik_doldur(m)
    return {"blur": blur, "clahe": iyi, "S": S, "otsu": otsu,
            "otsu_esik": float(otsu_esik), "maske": m}


def yaprak_maskesi_v2(bgr, kenar=8):
    """Arka plan modeli + a*b* renk farki + Otsu."""
    blur, iyi = on_isleme(bgr)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    kenar_m = np.zeros((h, w), bool)
    kenar_m[:kenar] = kenar_m[-kenar:] = True
    kenar_m[:, :kenar] = kenar_m[:, -kenar:] = True
    arka_plan = np.median(lab[kenar_m], axis=0)          # [L, a, b]
    # Ozel durum: kenarlarin cogu yesilse (a* < 120) yaprak tum kareyi kapliyordur
    if np.mean(lab[kenar_m][:, 1] < 120) > 0.6:
        m = np.full((h, w), 255, np.uint8)
        return {"blur": blur, "clahe": iyi, "S": np.zeros((h, w), np.uint8),
                "otsu": m, "otsu_esik": 0.0, "maske": m}
    fark = np.sqrt((lab[..., 1] - arka_plan[1]) ** 2 + (lab[..., 2] - arka_plan[2]) ** 2)
    fark8 = cv2.normalize(fark, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    t, otsu = cv2.threshold(fark8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, k, iterations=2)
    m = delik_doldur(m)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    m = en_buyuk_bilesen(m)
    m = delik_doldur(m)
    # "S" anahtari figurde 3. sutun olarak gosterilir (v2'de renk farki haritasi)
    return {"blur": blur, "clahe": iyi, "S": fark8, "otsu": otsu,
            "otsu_esik": float(t), "maske": m}


def referans_maske(seg_bgr):
    """PlantVillage segmented goruntusunde arka plan siyahtir."""
    gri = cv2.cvtColor(seg_bgr, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(gri, 15, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = en_buyuk_bilesen(m)
    return delik_doldur(m)


def iou_dice(pred, gt):
    p, g = pred > 0, gt > 0
    kesisim = np.logical_and(p, g).sum()
    birlesim = np.logical_or(p, g).sum()
    iou = kesisim / birlesim if birlesim else 1.0
    dice = 2 * kesisim / (p.sum() + g.sum()) if (p.sum() + g.sum()) else 1.0
    return float(iou), float(dice)


# ----------------------------------------------------------------------------
# Veri kumesi eslestirme
# ----------------------------------------------------------------------------
def _uuid(ad):
    """PlantVillage dosya adlarinin basindaki 36 karakterlik kimlik (varsa)."""
    k = ad.split("___")[0].lower()
    return k if len(k) == 36 and k.count("-") == 4 else None


def _uuidsuz(ad):
    """'<uuid>___RS_Rust 1563' -> 'rs_rust 1563' (UUID yoksa adin kendisi)."""
    return ad.split("___", 1)[1].lower() if _uuid(ad) else ad.lower()


def eslesmeleri_bul(color_dir, seg_dir):
    """color/<sinif>/<ad>.JPG  <->  segmented/<sinif>/<ad>_final_masked.jpg
    Ad tam eslesmezse once dosya basindaki UUID, sonra UUID'den sonraki ad
    ile eslestirilir (or. Corn Common_rust: renkli dosyalarda UUID yoktur)."""
    ciftler = []
    for sinif in sorted(p for p in Path(color_dir).iterdir() if p.is_dir()):
        seg_sinif = Path(seg_dir) / sinif.name
        if not seg_sinif.is_dir():
            continue
        tam, uuid_i, ad_i = {}, {}, {}
        for s in seg_sinif.iterdir():
            if s.suffix.lower() in IMG_EXT:
                kok = s.stem.replace("_final_masked", "")
                tam[kok.lower()] = s
                u = _uuid(kok)
                if u:
                    uuid_i.setdefault(u, s)
                ad_i.setdefault(_uuidsuz(kok), s)
        for c in sinif.iterdir():
            if c.suffix.lower() not in IMG_EXT:
                continue
            s = tam.get(c.stem.lower())
            if s is None and _uuid(c.stem):
                s = uuid_i.get(_uuid(c.stem))
            if s is None:
                s = ad_i.get(_uuidsuz(c.stem))
            if s is not None:
                ciftler.append((sinif.name, c, s))
    return ciftler


def oku(yol):
    # Windows'ta Turkce/ozel karakterli yollar icin imdecode
    veri = np.fromfile(str(yol), dtype=np.uint8)
    return cv2.imdecode(veri, cv2.IMREAD_COLOR)


# ----------------------------------------------------------------------------
# Gorseller
# ----------------------------------------------------------------------------
def rgb(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)


def kaplama(bgr, pred, gt):
    """Yesil: dogru, kirmizi: fazla (FP), mavi: eksik (FN)."""
    o = bgr.copy()
    p, g = pred > 0, gt > 0
    renk = np.zeros_like(o)
    renk[p & g] = (0, 200, 0)
    renk[p & ~g] = (0, 0, 255)
    renk[~p & g] = (255, 0, 0)
    alan = p | g
    o[alan] = (0.5 * o[alan] + 0.5 * renk[alan]).astype(np.uint8)
    return o


def adim_figuru(ornekler, yol, yontem="v1"):
    ucuncu = "HSV - S kanali" if yontem == "v1" else "a*b* renk farki"
    basliklar = ["Orijinal", "Gauss + CLAHE", ucuncu, "Otsu esikleme",
                 "Morfoloji sonrasi maske", "Referans (PlantVillage)", "Karsilastirma"]
    fig, ax = plt.subplots(len(ornekler), 7, figsize=(17, 2.6 * len(ornekler)))
    ax = np.atleast_2d(ax)
    for i, (ad, bgr, r, gt, iou) in enumerate(ornekler):
        goruntuler = [rgb(bgr), rgb(r["clahe"]), r["S"], r["otsu"], r["maske"], gt,
                      rgb(kaplama(bgr, r["maske"], gt))]
        for j, g in enumerate(goruntuler):
            ax[i, j].imshow(g, cmap="gray" if g.ndim == 2 else None)
            ax[i, j].axis("off")
            if i == 0:
                ax[i, j].set_title(basliklar[j], fontsize=9)
        ax[i, 3].text(2, 14, f"T={r['otsu_esik']:.0f}", color="white", fontsize=8,
                      bbox=dict(facecolor="black", alpha=0.6, pad=1))
        ax[i, 6].text(2, 14, f"IoU={iou:.3f}", color="white", fontsize=8,
                      bbox=dict(facecolor="black", alpha=0.6, pad=1))
        ax[i, 0].text(2, 250, ad[:28], color="white", fontsize=6,
                      bbox=dict(facecolor="black", alpha=0.6, pad=1))
    plt.tight_layout()
    plt.savefig(yol, dpi=130)
    plt.close()


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--color", required=True, help="PlantVillage 'color' klasoru")
    ap.add_argument("--segmented", required=True, help="PlantVillage 'segmented' klasoru")
    ap.add_argument("--n", type=int, default=100, help="Test edilecek goruntu sayisi")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="sonuclar_hafta1")
    ap.add_argument("--yontem", choices=["v1", "v2"], default="v2")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "maskeler").mkdir(parents=True, exist_ok=True)

    ciftler = eslesmeleri_bul(a.color, a.segmented)
    if not ciftler:
        raise SystemExit("Eslesen goruntu bulunamadi. --color ve --segmented yollarini kontrol edin.")
    print(f"Eslesen goruntu cifti: {len(ciftler)}")

    # Siniflardan dengeli ornekleme
    random.seed(a.seed)
    siniflar = {}
    for c in ciftler:
        siniflar.setdefault(c[0], []).append(c)
    for v in siniflar.values():
        random.shuffle(v)
    secim, i = [], 0
    while len(secim) < min(a.n, len(ciftler)):
        for v in siniflar.values():
            if i < len(v) and len(secim) < a.n:
                secim.append(v[i])
        i += 1

    satirlar, kayit = [], []
    for sinif, cyol, syol in secim:
        bgr, seg = oku(cyol), oku(syol)
        if bgr is None or seg is None:
            continue
        if seg.shape[:2] != bgr.shape[:2]:
            seg = cv2.resize(seg, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        t0 = time.perf_counter()
        r = yaprak_maskesi(bgr) if a.yontem == "v1" else yaprak_maskesi_v2(bgr)
        sure = (time.perf_counter() - t0) * 1000
        gt = referans_maske(seg)
        iou, dice = iou_dice(r["maske"], gt)
        satirlar.append({"sinif": sinif, "dosya": cyol.name, "iou": round(iou, 4),
                         "dice": round(dice, 4), "otsu_esik": r["otsu_esik"],
                         "sure_ms": round(sure, 2)})
        kayit.append((cyol.name, bgr, r, gt, iou))
        cv2.imencode(".png", r["maske"])[1].tofile(str(out / "maskeler" / (cyol.stem + "_maske.png")))

    # CSV
    with open(out / "sonuclar.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(satirlar)

    ious = np.array([s["iou"] for s in satirlar])
    dices = np.array([s["dice"] for s in satirlar])
    sureler = np.array([s["sure_ms"] for s in satirlar])

    # Sinif bazli
    sinif_ozet = {}
    for s in satirlar:
        sinif_ozet.setdefault(s["sinif"], []).append(s["iou"])
    with open(out / "sinif_bazli_iou.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["sinif", "goruntu_sayisi", "ortalama_iou", "min_iou"])
        for k, v in sorted(sinif_ozet.items(), key=lambda kv: np.mean(kv[1])):
            w.writerow([k, len(v), round(float(np.mean(v)), 4), round(float(np.min(v)), 4)])

    ozet = (
        f"Yontem                     : {a.yontem}\n"
        f"Test edilen goruntu sayisi : {len(satirlar)}\n"
        f"Sinif sayisi               : {len(sinif_ozet)}\n"
        f"Ortalama IoU               : {ious.mean():.4f}  (std {ious.std():.4f})\n"
        f"Medyan IoU                 : {np.median(ious):.4f}\n"
        f"Minimum IoU                : {ious.min():.4f}\n"
        f"IoU >= 0.90 olan oran      : %{100 * (ious >= 0.90).mean():.1f}\n"
        f"Ortalama Dice              : {dices.mean():.4f}\n"
        f"Ortalama islem suresi      : {sureler.mean():.2f} ms/goruntu\n"
        f"Hedef (H1: ort. IoU>=0.90) : {'SAGLANDI' if ious.mean() >= 0.90 else 'SAGLANAMADI'}\n"
    )
    (out / "ozet.txt").write_text(ozet, encoding="utf-8")
    print(ozet)

    # Figurler
    sirali = sorted(kayit, key=lambda x: x[4])
    idx = sorted({len(sirali) - 1, (3 * len(sirali)) // 4, len(sirali) // 2}, reverse=True)
    iyi_orn = [sirali[i] for i in idx]
    adim_figuru(iyi_orn, out / "sekil1_islem_adimlari.png", a.yontem)
    adim_figuru(sirali[:3], out / "sekil2_en_kotu_ornekler.png", a.yontem)

    plt.figure(figsize=(6, 3.5))
    plt.hist(ious, bins=20, color="#2f6f4f", edgecolor="white")
    plt.axvline(0.90, color="red", linestyle="--", label="Hedef IoU = 0,90")
    plt.axvline(ious.mean(), color="black", linestyle=":", label=f"Ortalama = {ious.mean():.3f}")
    plt.xlabel("IoU"); plt.ylabel("Goruntu sayisi"); plt.legend()
    plt.title("Yaprak maskesi IoU dagilimi")
    plt.tight_layout(); plt.savefig(out / "sekil3_iou_histogram.png", dpi=150); plt.close()

    print(f"Sonuclar '{out}' klasorune kaydedildi.")


if __name__ == "__main__":
    main()
