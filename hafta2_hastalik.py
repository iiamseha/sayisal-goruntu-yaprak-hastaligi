"""
MYAZ351 - Sayisal Goruntu Isleme Projesi
Hafta 2 (H2): Yaprak icindeki hastalikli bolgelerin segmentasyonu

Yontem (hafta1'deki v2 yaprak maskesi uzerine):
  1) Yaprak maskesi kenardan asindirilir (kenar karisik pikselleri disarida kalir).
  2) Yapragin kendi "saglikli" rengi: yaprak icindeki en yesil (%40 en dusuk a*)
     piksellerin a*, b* medyani.
  3) Renk lekeleri: yonlu renk kaymasi  d = (a* - a*_ref) + 0.5 (b* - b*_ref)
     Kahverengi/sari yone kayan pikseller pozitif, parlama/yansima negatif katki alir.
     Esik = max(Otsu, 12).
  4) Koyu lekeler: L kanalinda morfolojik black-hat (15x15) > 18 ve a* kaymasi > 7.
  5) Iki maske birlesir; acma/kapama + kucuk bilesenlerin (<12 piksel) elenmesi.
  6) Hastalik orani (%) = hastalikli piksel / yaprak pikseli x 100, leke sayisi.

Modlar:
  python hafta2_hastalik.py kontrol      -> sinif bazinda eslesen goruntu sayilari
  python hafta2_hastalik.py secim        -> elle etiketlenecek 15 goruntuyu secer
  python hafta2_hastalik.py degerlendir  -> elle maskelerle Dice / IoU / siddet hatasi
  python hafta2_hastalik.py toplu        -> H1 test kumesindeki 100 goruntuye uygular
"""
import argparse
import csv
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hafta1_yaprak_maskesi import (yaprak_maskesi_v2, eslesmeleri_bul, oku, iou_dice)

VERI = Path("PlantVillage-Dataset/raw")
ETIKET = Path("etiketleme")
ETIKET_SINIFLARI = [
    "Apple___Cedar_apple_rust",
    "Grape___Black_rot",
    "Potato___Early_blight",
    "Tomato___Early_blight",
    "Tomato___Septoria_leaf_spot",
]


# ----------------------------------------------------------------------------
# Hastalikli bolge segmentasyonu
# ----------------------------------------------------------------------------
def hastalik_maskesi(bgr, yaprak=None, t_min=12.0, b_agirlik=0.5, bh_boyut=15,
                     bh_esik=18.0, koyu_a=7.0, kenar_asinma=4, min_alan=12):
    if yaprak is None:
        yaprak = yaprak_maskesi_v2(bgr)["maske"]
    blur = cv2.GaussianBlur(bgr, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kenar_asinma + 1,) * 2)
    ic = cv2.erode(yaprak, k) > 0
    bos = np.zeros(yaprak.shape, np.uint8)
    if ic.sum() < 50:
        return {"maske": bos, "renk": bos, "koyu": bos, "fark": bos, "bh": bos,
                "esik": 0.0, "oran": 0.0, "leke": 0, "yaprak": yaprak}

    a, b = lab[..., 1], lab[..., 2]
    av = a[ic]
    sec = av <= np.percentile(av, 40)
    ref_a, ref_b = np.median(av[sec]), np.median(b[ic][sec])

    # 3) yonlu renk kaymasi
    fark = np.maximum((a - ref_a) + b_agirlik * (b - ref_b), 0)
    fark[~ic] = 0
    v = np.clip(fark[ic], 0, 255).astype(np.uint8).reshape(-1, 1)
    otsu, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    esik = max(float(otsu), t_min)
    renk = (fark > esik) & ic

    # 4) koyu lekeler: black-hat
    L = lab[..., 0].astype(np.uint8)
    kb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bh_boyut, bh_boyut))
    bh = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, kb)
    koyu = (bh > bh_esik) & ((a - ref_a) > koyu_a) & ic

    # 5) birlestir ve temizle
    m = (renk | koyu).astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k3)
    n, et, st, _ = cv2.connectedComponentsWithStats(m, 8)
    tut = np.zeros(n, bool)
    tut[1:] = st[1:, cv2.CC_STAT_AREA] >= min_alan
    temiz = np.where(tut[et], 255, 0).astype(np.uint8)

    oran = 100.0 * (temiz > 0).sum() / max(1, (yaprak > 0).sum())
    return {"maske": temiz, "renk": renk.astype(np.uint8) * 255,
            "koyu": koyu.astype(np.uint8) * 255,
            "fark": np.clip(fark * 4, 0, 255).astype(np.uint8), "bh": bh,
            "esik": esik, "oran": float(oran), "leke": int(tut.sum()), "yaprak": yaprak}


def isaretle(bgr, maske, yaprak=None, renk=(0, 0, 255)):
    o = bgr.copy()
    m = maske > 0
    o[m] = (0.45 * o[m] + 0.55 * np.array(renk)).astype(np.uint8)
    if yaprak is not None:
        cs, _ = cv2.findContours(yaprak, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(o, cs, -1, (255, 200, 0), 1)
    return o


def hata_analizi(bgr, pred, gt, yaprak):
    """Leke duzeyi basari ve hata kaynaklari (rapordaki Bolum 4 sayilari)."""
    p, g, y = pred > 0, gt > 0, yaprak > 0
    ng, lg = cv2.connectedComponents(g.astype(np.uint8))
    npd, lp = cv2.connectedComponents(p.astype(np.uint8))
    bulunan = sum(1 for i in range(1, ng) if p[lg == i].any())
    dogru_tahmin = sum(1 for i in range(1, npd) if g[lp == i].any())
    gi = (g & y).astype(np.uint8) * 255
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sari = (hsv[..., 0] >= 20) & (hsv[..., 0] <= 34) & (hsv[..., 1] > 90)
    fp = p & ~g
    return {
        "gt_leke": ng - 1, "bulunan_leke": bulunan,
        "tahmin_leke": npd - 1, "dogru_tahmin_leke": dogru_tahmin,
        "gt_yaprak_disi_oran": round(float((g & ~y).sum() / max(1, g.sum())), 4),
        "dice_yaprak_ici": round(iou_dice(pred, gi)[1], 4),
        "fp_sari_oran": round(float((fp & sari).sum() / max(1, fp.sum())), 4),
    }


def karsilastir(bgr, pred, gt):
    """Yesil: dogru (TP), kirmizi: fazla (FP), mavi: eksik (FN)."""
    o = bgr.copy()
    p, g = pred > 0, gt > 0
    for sec, rk in ((p & g, (0, 200, 0)), (p & ~g, (0, 0, 255)), (~p & g, (255, 0, 0))):
        o[sec] = (0.4 * o[sec] + 0.6 * np.array(rk)).astype(np.uint8)
    return o


def rgb(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)


def yaz_png(yol, img):
    cv2.imencode(".png", img)[1].tofile(str(yol))


# ----------------------------------------------------------------------------
# Modlar
# ----------------------------------------------------------------------------
def mod_kontrol(a):
    ciftler = eslesmeleri_bul(VERI / "color", VERI / "segmented")
    say = {}
    for s, _, _ in ciftler:
        say[s] = say.get(s, 0) + 1
    renkli = {p.name: sum(1 for _ in p.iterdir()) for p in (VERI / "color").iterdir() if p.is_dir()}
    print(f"{'sinif':55s} renkli  eslesen")
    for s in sorted(renkli):
        print(f"{s:55s} {renkli[s]:6d}  {say.get(s, 0):6d}")
    print(f"Toplam eslesen cift: {len(ciftler)} | eslesen sinif: {len(say)}/{len(renkli)}")


def h1_test_listesi():
    yol = Path("sonuclar_hafta1_v2/sonuclar.csv")
    if not yol.exists():
        return set(), []
    with open(yol, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    return {(r["sinif"], r["dosya"]) for r in rows}, rows


def mod_secim(a):
    """Her siniftan 3 goruntu (H1 test kumesi disindan), toplam 15."""
    test, _ = h1_test_listesi()
    random.seed(a.seed)
    hedef = ETIKET / "goruntuler"
    hedef.mkdir(parents=True, exist_ok=True)
    (ETIKET / "maskeler").mkdir(parents=True, exist_ok=True)
    satir = []
    for s in ETIKET_SINIFLARI:
        dosyalar = sorted(p for p in (VERI / "color" / s).iterdir()
                          if p.suffix.lower() in (".jpg", ".jpeg", ".png") and (s, p.name) not in test)
        for p in random.sample(dosyalar, a.adet):
            ad = f"{s}@{p.stem}.png"
            yaz_png(hedef / ad, oku(p))
            satir.append({"etiket_dosyasi": ad, "sinif": s, "kaynak": str(p)})
    with open(ETIKET / "liste.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["etiket_dosyasi", "sinif", "kaynak"], delimiter=";")
        w.writeheader(); w.writerows(satir)
    print(f"{len(satir)} goruntu '{hedef}' klasorune kopyalandi. Simdi: python etiketle.py")


def mod_degerlendir(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    gdir, mdir = ETIKET / "goruntuler", ETIKET / "maskeler"
    varyant = {
        "renk": dict(bh_esik=1e9),          # sadece yonlu renk kaymasi
        "koyu": dict(t_min=1e9),            # sadece black-hat
        "birlesik": dict(),                 # onerilen yontem
    }
    satirlar, kayit = [], []
    for g in sorted(gdir.glob("*.png")):
        mp = mdir / (g.stem + "_maske.png")
        if not mp.exists():
            print("Maske yok, atlandi:", g.name); continue
        bgr = oku(g)
        gt = (cv2.imdecode(np.fromfile(str(mp), np.uint8), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8) * 255
        yaprak = yaprak_maskesi_v2(bgr)["maske"]
        yalan = max(1, (yaprak > 0).sum())
        gercek_oran = 100.0 * (gt > 0).sum() / yalan
        sat = {"dosya": g.name, "sinif": g.name.split("@")[0], "gercek_oran": round(gercek_oran, 2)}
        for ad, kw in varyant.items():
            t0 = time.perf_counter()
            r = hastalik_maskesi(bgr, yaprak=yaprak, **kw)
            sure = (time.perf_counter() - t0) * 1000
            iou, dice = iou_dice(r["maske"], gt)
            sat[f"dice_{ad}"] = round(dice, 4)
            sat[f"iou_{ad}"] = round(iou, 4)
            if ad == "birlesik":
                sat["tahmin_oran"] = round(r["oran"], 2)
                sat["oran_hatasi"] = round(abs(r["oran"] - gercek_oran), 2)
                sat["leke"] = r["leke"]
                sat["sure_ms"] = round(sure, 2)
                sat.update(hata_analizi(bgr, r["maske"], gt, yaprak))
                kayit.append((g.name, bgr, r, gt, dice))
        satirlar.append(sat)
    if not satirlar:
        raise SystemExit("Hic maske bulunamadi. Once 'python etiketle.py' ile etiketleyin.")

    with open(out / "sonuclar.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()), delimiter=";")
        w.writeheader(); w.writerows(satirlar)

    def ort(k): return float(np.mean([s[k] for s in satirlar]))
    def maks(k): return float(np.max([s[k] for s in satirlar]))
    def top(k): return int(np.sum([s[k] for s in satirlar]))
    siniflar = sorted({s["sinif"] for s in satirlar})
    sinif_satir = "\n".join(
        f"  {c:32s} Dice={np.mean([s['dice_birlesik'] for s in satirlar if s['sinif']==c]):.3f}"
        for c in siniflar)
    d_bir = np.array([s["dice_birlesik"] for s in satirlar])
    ozet = (
        f"Elle etiketlenmis goruntu sayisi : {len(satirlar)}\n"
        f"Ortalama Dice (sadece renk)      : {ort('dice_renk'):.4f}\n"
        f"Ortalama Dice (sadece black-hat) : {ort('dice_koyu'):.4f}\n"
        f"Ortalama Dice (birlesik yontem)  : {ort('dice_birlesik'):.4f}  (std {d_bir.std():.4f}, min {d_bir.min():.4f})\n"
        f"Ortalama IoU  (birlesik yontem)  : {ort('iou_birlesik'):.4f}\n"
        f"Hastalik orani ort. mutlak hata  : {ort('oran_hatasi'):.2f} yuzde puan\n"
        f"Ortalama islem suresi            : {ort('sure_ms'):.2f} ms/goruntu\n"
        f"Sinif bazinda Dice (birlesik):\n{sinif_satir}\n"
        f"Hedef (H2: ort. Dice >= 0.75)    : {'SAGLANDI' if ort('dice_birlesik') >= 0.75 else 'SAGLANAMADI'}\n"
        f"--- Leke duzeyi ---\n"
        f"Duyarlilik (bulunan / elle isaretli leke) : %{100*top('bulunan_leke')/max(1,top('gt_leke')):.1f} ({top('bulunan_leke')}/{top('gt_leke')})\n"
        f"Kesinlik (gercek lekeye denk gelen tahmin): %{100*top('dogru_tahmin_leke')/max(1,top('tahmin_leke')):.1f} ({top('dogru_tahmin_leke')}/{top('tahmin_leke')})\n"
        f"--- Hata kaynaklari ---\n"
        f"Elle isaretli alanin yaprak maskesi disinda kalan orani: ort. %{100*ort('gt_yaprak_disi_oran'):.1f}, maks %{100*maks('gt_yaprak_disi_oran'):.1f}\n"
        f"Dice (yalnizca yaprak maskesi icindeki referansa gore)  : {ort('dice_yaprak_ici'):.4f}\n"
        f"Yanlis pozitif piksellerin sari (kloroz) tonlu orani   : ort. %{100*ort('fp_sari_oran'):.1f}\n"
    )
    (out / "ozet.txt").write_text(ozet, encoding="utf-8")
    print(ozet)

    sirali = sorted(kayit, key=lambda x: x[4])
    def figur(liste, yol):
        bas = ["Orijinal", "Elle etiket (referans)", "Yontem ciktisi", "Karsilastirma"]
        fig, ax = plt.subplots(len(liste), 4, figsize=(10, 2.6 * len(liste)))
        ax = np.atleast_2d(ax)
        for i, (ad, bgr, r, gt, dice) in enumerate(liste):
            ims = [rgb(bgr), rgb(isaretle(bgr, gt, r["yaprak"], (255, 0, 0))),
                   rgb(isaretle(bgr, r["maske"], r["yaprak"])), rgb(karsilastir(bgr, r["maske"], gt))]
            for j, im in enumerate(ims):
                ax[i, j].imshow(im); ax[i, j].axis("off")
                if i == 0: ax[i, j].set_title(bas[j], fontsize=9)
            ax[i, 0].text(2, 250, ad.split("@")[0][:30], color="white", fontsize=7,
                          bbox=dict(facecolor="black", alpha=0.6, pad=1))
            ax[i, 3].text(2, 14, f"Dice={dice:.3f}", color="white", fontsize=8,
                          bbox=dict(facecolor="black", alpha=0.6, pad=1))
        plt.tight_layout(); plt.savefig(yol, dpi=130); plt.close()
    orta = len(sirali) // 2
    figur([sirali[-1], sirali[orta], sirali[0]], out / "sekil1_iyi_orta_kotu.png")
    figur(sirali[:3], out / "sekil2_en_kotu_ornekler.png")

    # ara adimlar figuru (en iyi ornek)
    ad, bgr, r, gt, _ = sirali[-1]
    adimlar = [("Orijinal", rgb(bgr)), ("Yonlu renk farki", r["fark"]), ("Renk maskesi", r["renk"]),
               ("L black-hat", np.clip(r["bh"].astype(np.float32) * 4, 0, 255).astype(np.uint8)),
               ("Koyu leke maskesi", r["koyu"]), ("Birlesik + morfoloji", r["maske"])]
    fig, ax = plt.subplots(1, 6, figsize=(15, 2.8))
    for j, (t, im) in enumerate(adimlar):
        ax[j].imshow(im, cmap="gray" if im.ndim == 2 else None); ax[j].axis("off"); ax[j].set_title(t, fontsize=9)
    plt.tight_layout(); plt.savefig(out / "sekil3_islem_adimlari.png", dpi=130); plt.close()
    print(f"Sonuclar '{out}' klasorune kaydedildi.")


def mod_toplu(a):
    """H1 test kumesindeki 100 goruntude hastalik oranlari: saglikli vs hastalikli."""
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    _, rows = h1_test_listesi()
    if not rows:
        raise SystemExit("sonuclar_hafta1_v2/sonuclar.csv bulunamadi.")
    satir = []
    for r0 in rows:
        p = VERI / "color" / r0["sinif"] / r0["dosya"]
        bgr = oku(p)
        if bgr is None: continue
        r = hastalik_maskesi(bgr)
        satir.append({"sinif": r0["sinif"], "dosya": r0["dosya"],
                      "saglikli": int("healthy" in r0["sinif"]),
                      "hastalik_orani": round(r["oran"], 2), "leke": r["leke"]})
    with open(out / "toplu_sonuclar.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(satir[0].keys()), delimiter=";")
        w.writeheader(); w.writerows(satir)
    s = np.array([x["hastalik_orani"] for x in satir if x["saglikli"]])
    h = np.array([x["hastalik_orani"] for x in satir if not x["saglikli"]])
    ozet = (f"Goruntu: {len(satir)} (saglikli {len(s)}, hastalikli {len(h)})\n"
            f"Saglikli yapraklar   : ort. hastalik orani %{s.mean():.2f}, medyan %{np.median(s):.2f}, maks %{s.max():.2f}\n"
            f"Hastalikli yapraklar : ort. hastalik orani %{h.mean():.2f}, medyan %{np.median(h):.2f}\n")
    for e in (1, 2, 3, 5):
        dog = ((s < e).sum() + (h >= e).sum()) / len(satir)
        ozet += f"  Esik %{e}: saglikli/hastalikli ayirma dogrulugu %{100*dog:.1f}\n"
    (out / "toplu_ozet.txt").write_text(ozet, encoding="utf-8")
    print(ozet)
    plt.figure(figsize=(6, 3.4))
    bins = np.linspace(0, max(30, float(h.max()) if len(h) else 30), 31)
    plt.hist(s, bins=bins, alpha=0.75, label=f"Saglikli (n={len(s)})", color="#15803d")
    plt.hist(h, bins=bins, alpha=0.6, label=f"Hastalikli (n={len(h)})", color="#b91c1c")
    plt.xlabel("Hesaplanan hastalik orani (%)"); plt.ylabel("Goruntu sayisi"); plt.legend()
    plt.tight_layout(); plt.savefig(out / "sekil4_saglikli_hastalikli_dagilim.png", dpi=150); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mod", choices=["kontrol", "secim", "degerlendir", "toplu"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--adet", type=int, default=3, help="secim: sinif basina goruntu")
    ap.add_argument("--out", default="sonuclar_hafta2")
    a = ap.parse_args()
    {"kontrol": mod_kontrol, "secim": mod_secim, "degerlendir": mod_degerlendir, "toplu": mod_toplu}[a.mod](a)


if __name__ == "__main__":
    main()
