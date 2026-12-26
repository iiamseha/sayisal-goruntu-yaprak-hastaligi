"""
MYAZ351 - Final deneyleri. Tum sonuclar 'sonuclar_final/' klasorune yazilir.

Modlar:
  python final_degerlendirme.py secim_test   -> H2 icin 15 YENI test goruntusu (etiketleme_test/)
  python final_degerlendirme.py h1 [--tum]   -> yaprak maskesi: v1, v2, v3 (100 test; --tum: tum veri)
  python final_degerlendirme.py h2           -> hastalikli bolge: temel yontemler, v2, v3, ablasyon
                                               (gelistirme = etiketleme/, test = etiketleme_test/)
  python final_degerlendirme.py h3 [--tum]   -> saglikli/hastalikli: esik gelistirme kumesinde (H1 listesi)
                                               secilir, 400 yeni test goruntusunde olculur
                                               (--tum: ayni esiklerle gelistirme disindaki TUM veri)
  python final_degerlendirme.py hepsi [--tum]

Veri ayrimi (sizinti olmamasi icin, hicbir goruntu iki kumede yer almaz):
  H1 test listesi (100)         : sonuclar_hafta1_v2/sonuclar.csv  -> H1 testi, H3 esik secimi
  H2 gelistirme (15)            : etiketleme/      (yontem bunlarla gelistirildi)
  H2 test (15)                  : etiketleme_test/ (yalnizca bir kez olcum icin)
  H3 test (400)                 : yukaridakilerin hicbirinde olmayan, siniflara dengeli dagilmis
"""
import argparse
import csv
import random
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from hafta1_yaprak_maskesi import (eslesmeleri_bul, oku, iou_dice, referans_maske,
                                   yaprak_maskesi, yaprak_maskesi_v2)
from hafta2_hastalik import hastalik_maskesi, ETIKET_SINIFLARI, yaz_png
from final_yontem import (yaprak_maskesi_v3, hastalik_v3, temel_hsv, temel_kmeans,
                          SIDDET_ESIKLERI)

VERI = Path("PlantVillage-Dataset/raw")
OUT = Path("sonuclar_final")
GEL = Path("etiketleme")
TEST = Path("etiketleme_test")
IMG_EXT = {".jpg", ".jpeg", ".png"}


def rgb(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)


def csv_yaz(yol, satirlar):
    if not satirlar:
        print(f"UYARI: {yol} icin veri yok, yazilmadi.")
        return
    with open(yol, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(satirlar)


def h1_listesi():
    with open("sonuclar_hafta1_v2/sonuclar.csv", encoding="utf-8-sig") as f:
        return [(r["sinif"], r["dosya"]) for r in csv.DictReader(f, delimiter=";")]


def etiketli_kaynaklar(klasor):
    yol = klasor / "liste.csv"
    if not yol.exists():
        return set()
    with open(yol, encoding="utf-8-sig") as f:
        return {(r["sinif"], Path(r["kaynak"]).name) for r in csv.DictReader(f, delimiter=";")}


# ----------------------------------------------------------------------------
# secim_test
# ----------------------------------------------------------------------------
def mod_secim_test(a):
    haric = set(h1_listesi()) | etiketli_kaynaklar(GEL)
    random.seed(2026)
    (TEST / "goruntuler").mkdir(parents=True, exist_ok=True)
    (TEST / "maskeler").mkdir(parents=True, exist_ok=True)
    satir = []
    for s in ETIKET_SINIFLARI:
        aday = sorted(p for p in (VERI / "color" / s).iterdir()
                      if p.suffix.lower() in IMG_EXT and (s, p.name) not in haric)
        for p in random.sample(aday, 3):
            ad = f"{s}@{p.stem}.png"
            yaz_png(TEST / "goruntuler" / ad, oku(p))
            satir.append({"etiket_dosyasi": ad, "sinif": s, "kaynak": str(p)})
    csv_yaz(TEST / "liste.csv", satir)
    print(f"{len(satir)} yeni test goruntusu '{TEST}/goruntuler' klasorune kopyalandi.")
    print("Simdi: python etiketle.py --klasor etiketleme_test")


# ----------------------------------------------------------------------------
# H1
# ----------------------------------------------------------------------------
def _h1_is(arg):
    sinif, c, s = arg
    cv2.setNumThreads(1)
    bgr, seg = oku(c), oku(s)
    if bgr is None or seg is None:
        return None
    if seg.shape[:2] != bgr.shape[:2]:
        seg = cv2.resize(seg, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    gt = referans_maske(seg)
    return (sinif, iou_dice(yaprak_maskesi_v2(bgr)["maske"], gt)[0],
            iou_dice(yaprak_maskesi_v3(bgr)["maske"], gt)[0])


def mod_h1(a):
    OUT.mkdir(exist_ok=True)
    liste = set(h1_listesi())
    ciftler = eslesmeleri_bul(VERI / "color", VERI / "segmented")
    test = [c for c in ciftler if (c[0], c[1].name) in liste]
    yontem = {"v1 (HSV-S + Otsu)": lambda b: yaprak_maskesi(b)["maske"],
              "v2 (a*b* farki + Otsu)": lambda b: yaprak_maskesi_v2(b)["maske"],
              "v3 (v2 + yonlu histerezis)": lambda b: yaprak_maskesi_v3(b)["maske"]}
    sat, ozet = [], {}
    for sinif, c, s in test:
        bgr = oku(c)
        gt = referans_maske(oku(s))
        r = {"sinif": sinif, "dosya": c.name}
        for ad, f in yontem.items():
            t0 = time.perf_counter()
            m = f(bgr)
            sure = (time.perf_counter() - t0) * 1000
            iou, dice = iou_dice(m, gt)
            r[f"iou_{ad.split()[0]}"] = round(iou, 4)
            ozet.setdefault(ad, {"iou": [], "dice": [], "sure": []})
            ozet[ad]["iou"].append(iou); ozet[ad]["dice"].append(dice); ozet[ad]["sure"].append(sure)
        sat.append(r)
    csv_yaz(OUT / "h1_test.csv", sat)
    tablo = [{"yontem": ad, "n": len(v["iou"]),
              "iou_ort": round(np.mean(v["iou"]), 4), "iou_std": round(np.std(v["iou"]), 4),
              "iou_medyan": round(np.median(v["iou"]), 4),
              "iou_090_orani": round(float(np.mean(np.array(v["iou"]) >= 0.90)), 4),
              "dice_ort": round(np.mean(v["dice"]), 4), "sure_ms": round(np.mean(v["sure"]), 2)}
             for ad, v in ozet.items()]
    csv_yaz(OUT / "h1_ozet.csv", tablo)
    for t in tablo:
        print(t)

    if a.tum:
        print(f"Tum veri: {len(ciftler)} cift isleniyor (birkac dakika surebilir)...")
        with Pool() as p:
            res = [r for r in p.imap_unordered(_h1_is, ciftler, chunksize=64) if r]
        v2 = np.array([r[1] for r in res]); v3 = np.array([r[2] for r in res])
        sinif_say = len({r[0] for r in res})
        s = [{"kume": "tum veri", "n": len(res), "sinif": sinif_say,
              "v2_iou_ort": round(v2.mean(), 4), "v2_iou_medyan": round(float(np.median(v2)), 4),
              "v2_iou_090_orani": round(float((v2 >= 0.9).mean()), 4),
              "v3_iou_ort": round(v3.mean(), 4), "v3_iou_medyan": round(float(np.median(v3)), 4),
              "v3_iou_090_orani": round(float((v3 >= 0.9).mean()), 4)}]
        csv_yaz(OUT / "h1_tum_veri.csv", s)
        print(s[0])


# ----------------------------------------------------------------------------
# H2
# ----------------------------------------------------------------------------
YONTEMLER_H2 = {
    "B1 HSV ton esigi": lambda b: temel_hsv(b),
    "B2 K-means (k=3)": lambda b: temel_kmeans(b),
    "v2 (2. ara rapor)": lambda b: (lambda r: {"lezyon": r["maske"], "yaprak": r["yaprak"],
                                               "lezyon_oran": r["oran"]})(hastalik_maskesi(b)),
    "v3 (onerilen)": lambda b: hastalik_v3(b),
}
ABLASYON = [
    ("v2 (baslangic)", dict(histerezis=False, leke_doldur=False, kloroz_ayir=False, kurumus_ekle=False)),
    ("+ yonlu histerezis", dict(histerezis=True, leke_doldur=False, kloroz_ayir=False, kurumus_ekle=False)),
    ("+ leke ici doldurma", dict(histerezis=True, leke_doldur=True, kloroz_ayir=False, kurumus_ekle=False)),
    ("+ kloroz ayrimi", dict(histerezis=True, leke_doldur=True, kloroz_ayir=True, kurumus_ekle=False)),
    ("+ kurumus doku (v3)", dict(histerezis=True, leke_doldur=True, kloroz_ayir=True, kurumus_ekle=True)),
]


def leke_duzeyi(pred, gt):
    p, g = pred > 0, gt > 0
    ng, lg = cv2.connectedComponents(g.astype(np.uint8))
    npd, lp = cv2.connectedComponents(p.astype(np.uint8))
    bul = sum(1 for i in range(1, ng) if p[lg == i].any())
    dog = sum(1 for i in range(1, npd) if g[lp == i].any())
    return bul, ng - 1, dog, npd - 1


def h2_kume(klasor):
    out = []
    for g in sorted((klasor / "goruntuler").glob("*.png")):
        mp = klasor / "maskeler" / (g.stem + "_maske.png")
        if not mp.exists():
            continue
        gt = (cv2.imdecode(np.fromfile(str(mp), np.uint8), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8) * 255
        out.append((g, oku(g), gt))
    return out


def h2_olc(kume, f):
    d, i, bul, gl, dog, tl, mae, sure, tek = [], [], 0, 0, 0, 0, [], [], []
    for g, bgr, gt in kume:
        t0 = time.perf_counter()
        r = f(bgr)
        sure.append((time.perf_counter() - t0) * 1000)
        iou, dice = iou_dice(r["lezyon"], gt)
        d.append(dice); i.append(iou)
        b_, g_, d_, t_ = leke_duzeyi(r["lezyon"], gt)
        bul += b_; gl += g_; dog += d_; tl += t_
        gercek = 100.0 * (gt > 0).sum() / max(1, (r["yaprak"] > 0).sum())
        mae.append(abs(r["lezyon_oran"] - gercek))
        tek.append((g.name, dice, r))
    return {"dice_ort": np.mean(d), "dice_std": np.std(d), "iou_ort": np.mean(i),
            "leke_duyarlilik": bul / max(1, gl), "leke_kesinlik": dog / max(1, tl),
            "leke_f1": 2 * (bul / max(1, gl)) * (dog / max(1, tl)) / max(1e-9, (bul / max(1, gl)) + (dog / max(1, tl))),
            "oran_mae": np.mean(mae), "sure_ms": np.mean(sure), "n": len(d), "tek": tek,
            "dice_liste": d}


def mod_h2(a):
    OUT.mkdir(exist_ok=True)
    kumeler = {"gelistirme": h2_kume(GEL), "test": h2_kume(TEST)}
    if not kumeler["test"]:
        print("UYARI: etiketleme_test/ bos. Once secim_test + etiketle.py --klasor etiketleme_test")
    tablo, ab, sinif_satir, tek_test = [], [], [], {}
    for kume_ad, kume in kumeler.items():
        if not kume:
            continue
        for ad, f in YONTEMLER_H2.items():
            r = h2_olc(kume, f)
            tablo.append({"kume": kume_ad, "yontem": ad, "n": r["n"],
                          "dice_ort": round(r["dice_ort"], 4), "dice_std": round(r["dice_std"], 4),
                          "iou_ort": round(r["iou_ort"], 4),
                          "leke_duyarlilik": round(r["leke_duyarlilik"], 4),
                          "leke_kesinlik": round(r["leke_kesinlik"], 4), "leke_f1": round(r["leke_f1"], 4),
                          "oran_mae_yp": round(r["oran_mae"], 2), "sure_ms": round(r["sure_ms"], 2)})
            if kume_ad == "test":
                tek_test[ad] = r["tek"]
            if ad == "v3 (onerilen)":
                for sinif in ETIKET_SINIFLARI:
                    v = [dc for (n_, dc, _) in r["tek"] if n_.startswith(sinif + "@")]
                    if v:
                        sinif_satir.append({"kume": kume_ad, "sinif": sinif, "n": len(v),
                                            "dice_ort": round(float(np.mean(v)), 4)})
        for ad, kw in ABLASYON:
            r = h2_olc(kume, lambda b, kw=kw: hastalik_v3(b, **kw))
            ab.append({"kume": kume_ad, "adim": ad, "dice_ort": round(r["dice_ort"], 4),
                       "leke_f1": round(r["leke_f1"], 4), "oran_mae_yp": round(r["oran_mae"], 2)})
    csv_yaz(OUT / "h2_yontemler.csv", tablo)
    csv_yaz(OUT / "h2_ablasyon.csv", ab)
    if sinif_satir:
        csv_yaz(OUT / "h2_sinif_bazinda.csv", sinif_satir)
    for t in tablo:
        print(t)
    for t in ab:
        print(t)

    # Ablasyon grafigi
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    adlar = [x for x, _ in ABLASYON]
    xs = np.arange(len(adlar))
    for j, (kume_ad, renk) in enumerate((("gelistirme", "#94a3b8"), ("test", "#1d4ed8"))):
        v = [next((r["dice_ort"] for r in ab if r["kume"] == kume_ad and r["adim"] == x), np.nan) for x in adlar]
        ax.bar(xs + (j - 0.5) * 0.38, v, 0.38, label=kume_ad, color=renk)
        for xx, vv in zip(xs + (j - 0.5) * 0.38, v):
            if not np.isnan(vv):
                ax.text(xx, vv + 0.01, f"{vv:.2f}", ha="center", fontsize=7)
    ax.set_xticks(xs); ax.set_xticklabels(adlar, fontsize=8, rotation=12)
    ax.set_ylabel("Ortalama Dice"); ax.set_ylim(0, 1); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUT / "sekil_ablasyon.png", dpi=160); plt.close()

    # Test ornekleri: en iyi / ortanca / en kotu (v3), tum yontemler yan yana
    if tek_test:
        v3 = sorted(tek_test["v3 (onerilen)"], key=lambda x: x[1])
        sec = [v3[-1], v3[len(v3) // 2], v3[0]]
        kume = {g.name: (bgr, gt) for g, bgr, gt in kumeler["test"]}
        sutun = ["Orijinal", "Elle etiket"] + list(YONTEMLER_H2)
        fig, ax = plt.subplots(3, len(sutun), figsize=(2.3 * len(sutun), 7.2))
        for i, (ad, _, _) in enumerate(sec):
            bgr, gt = kume[ad]
            ims = [rgb(bgr), rgb(isaretle(bgr, gt, (255, 0, 0)))]
            for y in YONTEMLER_H2:
                r = next(r for (n_, _, r) in tek_test[y] if n_ == ad)
                dc = next(dc for (n_, dc, _) in tek_test[y] if n_ == ad)
                ims.append((rgb(karsilastir(bgr, r["lezyon"], gt)), dc))
            for j, im in enumerate(ims):
                dc = None
                if isinstance(im, tuple):
                    im, dc = im
                ax[i, j].imshow(im); ax[i, j].axis("off")
                if i == 0:
                    ax[i, j].set_title(sutun[j], fontsize=8)
                if dc is not None:
                    ax[i, j].text(3, 16, f"Dice={dc:.2f}", color="white", fontsize=7,
                                  bbox=dict(facecolor="black", alpha=0.6, pad=1))
            ax[i, 0].text(3, 250, ad.split("@")[0][:28], color="white", fontsize=6,
                          bbox=dict(facecolor="black", alpha=0.6, pad=1))
        plt.tight_layout(); plt.savefig(OUT / "sekil_h2_test_ornekleri.png", dpi=130); plt.close()

    # v3 ara adimlari (gelistirme kumesinden bir ornek)
    if kumeler["gelistirme"]:
        g, bgr, gt = kumeler["gelistirme"][7]
        r = hastalik_v3(bgr)
        y = yaprak_maskesi_v3(bgr)
        o = bgr.copy()
        o[r["kloroz"] > 0] = (0.4 * o[r["kloroz"] > 0] + 0.6 * np.array([0, 220, 255])).astype(np.uint8)
        o[r["lezyon"] > 0] = (0.4 * o[r["lezyon"] > 0] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
        cs, _ = cv2.findContours(r["yaprak"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(o, cs, -1, (255, 200, 0), 1)
        adim = [("(a) Orijinal", rgb(bgr)), ("(b) Yaprak: cekirdek", y["cekirdek"]),
                ("(c) Yaprak: histerezis", y["maske"]), ("(d) Yonlu renk farki", r["fark"]),
                ("(e) L black-hat", np.clip(r["bh"].astype(np.float32) * 4, 0, 255).astype(np.uint8)),
                ("(f) Lezyon / kloroz", rgb(o))]
        fig, ax = plt.subplots(1, 6, figsize=(15, 2.9))
        for j, (t, im) in enumerate(adim):
            ax[j].imshow(im, cmap="gray" if im.ndim == 2 else None); ax[j].axis("off")
            ax[j].set_title(t, fontsize=9)
        plt.tight_layout(); plt.savefig(OUT / "sekil_v3_adimlar.png", dpi=150); plt.close()


def isaretle(bgr, m, renk):
    o = bgr.copy()
    s = m > 0
    o[s] = (0.4 * o[s] + 0.6 * np.array(renk)).astype(np.uint8)
    return o


def karsilastir(bgr, pred, gt):
    o = bgr.copy()
    p, g = pred > 0, gt > 0
    for sec, rk in ((p & g, (0, 200, 0)), (p & ~g, (0, 0, 255)), (~p & g, (255, 0, 0))):
        o[sec] = (0.35 * o[sec] + 0.65 * np.array(rk)).astype(np.uint8)
    return o


# ----------------------------------------------------------------------------
# H3
# ----------------------------------------------------------------------------
SKOR_H3 = {
    "B1 HSV ton esigi": lambda b: temel_hsv(b)["lezyon_oran"],
    "v2 (2. ara rapor)": lambda b: hastalik_maskesi(b)["oran"],
    "v3 (onerilen)": lambda b: hastalik_v3(b)["lezyon_oran"],
}


def _h3_is(arg):
    cv2.setNumThreads(1)
    sinif, yol = arg
    bgr = oku(yol)
    if bgr is None:
        return None
    r3 = hastalik_v3(bgr)
    return {"sinif": sinif, "dosya": Path(yol).name, "gercek": int("healthy" not in sinif),
            "B1 HSV ton esigi": temel_hsv(bgr)["lezyon_oran"],
            "v2 (2. ara rapor)": hastalik_maskesi(bgr)["oran"],
            "v3 (onerilen)": r3["lezyon_oran"], "v3_kloroz": r3["kloroz_oran"],
            "v3_leke": r3["leke"], "v3_siddet": r3["siddet"]}


def auc(skor, y):
    skor, y = np.asarray(skor), np.asarray(y)
    pos, neg = skor[y == 1], skor[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort().astype(float) + 1
    # esit degerler icin ortalama sira
    for v in np.unique(s):
        idx = s == v
        r[idx] = r[idx].mean()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def esik_sec(skor, y):
    aday = np.unique(np.concatenate([[0.0], np.round(skor, 3)]))
    best = max(aday, key=lambda t: (np.mean((skor >= t).astype(int) == y), -t))
    return float(best)


def metrikler(skor, y, t):
    p = (np.asarray(skor) >= t).astype(int)
    y = np.asarray(y)
    tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn)
    return {"esik": round(t, 3), "dogruluk": round((tp + tn) / len(y), 4), "kesinlik": round(pr, 4),
            "duyarlilik": round(rc, 4), "f1": round(2 * pr * rc / max(1e-9, pr + rc), 4),
            "ozgulluk": round(tn / max(1, tn + fp), 4), "auc": round(auc(skor, y), 4),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def mod_h3(a):
    OUT.mkdir(exist_ok=True)
    gel_liste = h1_listesi()
    haric = set(gel_liste) | etiketli_kaynaklar(GEL) | etiketli_kaynaklar(TEST)
    random.seed(2027)
    siniflar = sorted(p for p in (VERI / "color").iterdir() if p.is_dir())
    havuz = {}
    for s in siniflar:
        d = [p for p in s.iterdir() if p.suffix.lower() in IMG_EXT and (s.name, p.name) not in haric]
        random.shuffle(d)
        havuz[s.name] = d
    test, i = [], 0
    while len(test) < a.h3_n:
        for s in sorted(havuz):
            if i < len(havuz[s]) and len(test) < a.h3_n:
                test.append((s, str(havuz[s][i])))
        i += 1
    gel = [(s, str(VERI / "color" / s / f)) for s, f in gel_liste]

    with Pool() as p:
        gsat = [r for r in p.map(_h3_is, gel) if r]
        tsat = [r for r in p.map(_h3_is, test) if r]
    csv_yaz(OUT / "h3_gelistirme.csv", gsat)
    csv_yaz(OUT / "h3_test.csv", tsat)

    tablo = []
    for ad in SKOR_H3:
        gs = np.array([r[ad] for r in gsat]); gy = np.array([r["gercek"] for r in gsat])
        ts = np.array([r[ad] for r in tsat]); ty = np.array([r["gercek"] for r in tsat])
        t = esik_sec(gs, gy)
        m = metrikler(ts, ty, t)
        m = {"yontem": ad, "gel_n": len(gs), "test_n": len(ts),
             "test_saglikli": int((ty == 0).sum()), "test_hastalikli": int((ty == 1).sum()), **m}
        tablo.append(m)
        print(m)
    csv_yaz(OUT / "h3_ozet.csv", tablo)

    # Karisiklik matrisi (v3)
    m = next(x for x in tablo if x["yontem"] == "v3 (onerilen)")
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for i_ in range(2):
        for j_ in range(2):
            ax.text(j_, i_, str(cm[i_, j_]), ha="center", va="center",
                    color="white" if cm[i_, j_] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Saglikli", "Hastalikli"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Saglikli", "Hastalikli"])
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gercek")
    ax.set_title(f"v3, esik %{m['esik']:.2f} | dogruluk %{100*m['dogruluk']:.1f}", fontsize=9)
    plt.tight_layout(); plt.savefig(OUT / "sekil_karisiklik_matrisi.png", dpi=170); plt.close()

    # ROC
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    for ad, renk in zip(SKOR_H3, ("#94a3b8", "#f59e0b", "#1d4ed8")):
        s_ = np.array([r[ad] for r in tsat]); y_ = np.array([r["gercek"] for r in tsat])
        ts_ = np.unique(np.concatenate([[-1], s_, [1e9]]))
        tpr = [((s_ >= t) & (y_ == 1)).sum() / max(1, (y_ == 1).sum()) for t in ts_]
        fpr = [((s_ >= t) & (y_ == 0)).sum() / max(1, (y_ == 0).sum()) for t in ts_]
        ax.plot(fpr, tpr, color=renk, label=f"{ad} (AUC={auc(s_, y_):.3f})", lw=1.6)
    ax.plot([0, 1], [0, 1], ":", color="gray")
    ax.set_xlabel("Yanlis pozitif orani"); ax.set_ylabel("Dogru pozitif orani")
    ax.legend(fontsize=7, loc="lower right")
    plt.tight_layout(); plt.savefig(OUT / "sekil_roc.png", dpi=170); plt.close()

    # Siddet duzeyi dagilimi (hastalikli siniflar, v3)
    sd = {}
    for r in tsat:
        if r["gercek"]:
            sd[r["v3_siddet"]] = sd.get(r["v3_siddet"], 0) + 1
    sinif_tab = []
    for s in sorted({r["sinif"] for r in tsat}):
        rs = [r for r in tsat if r["sinif"] == s]
        sinif_tab.append({"sinif": s, "n": len(rs),
                          "lezyon_ort": round(float(np.mean([r["v3 (onerilen)"] for r in rs])), 2),
                          "kloroz_ort": round(float(np.mean([r["v3_kloroz"] for r in rs])), 2),
                          "hastalikli_tahmin_orani": round(float(np.mean([r["v3 (onerilen)"] >= m["esik"] for r in rs])), 3)})
    csv_yaz(OUT / "h3_sinif_bazinda.csv", sinif_tab)
    csv_yaz(OUT / "h3_siddet_dagilimi.csv", [{"duzey": k, "adet": v} for k, v in sorted(sd.items())])
    print("Siddet dagilimi (hastalikli test goruntuleri):", sd)

    if a.tum:
        # Tum veri: gelistirme ve etiketli kumeler disindaki TUM goruntuler (esikler ayni)
        tum = [(s, str(p)) for s in sorted(havuz) for p in havuz[s]]
        print(f"H3 tum veri: {len(tum)} goruntu isleniyor (birkac dakika surebilir)...")
        with Pool() as p:
            asat = [r for r in p.imap_unordered(_h3_is, tum, chunksize=64) if r]
        csv_yaz(OUT / "h3_tum_veri.csv", asat)
        ttab = []
        for ad in SKOR_H3:
            esik = next(x["esik"] for x in tablo if x["yontem"] == ad)
            s_ = np.array([r[ad] for r in asat]); y_ = np.array([r["gercek"] for r in asat])
            mm = {"yontem": ad, "test_n": len(s_), "test_saglikli": int((y_ == 0).sum()),
                  "test_hastalikli": int((y_ == 1).sum()), **metrikler(s_, y_, esik)}
            ttab.append(mm)
            print(mm)
        csv_yaz(OUT / "h3_tum_veri_ozet.csv", ttab)
        sinif_tab = []
        e3 = next(x["esik"] for x in tablo if x["yontem"] == "v3 (onerilen)")
        for s in sorted({r["sinif"] for r in asat}):
            rs = [r for r in asat if r["sinif"] == s]
            sinif_tab.append({"sinif": s, "n": len(rs),
                              "lezyon_ort": round(float(np.mean([r["v3 (onerilen)"] for r in rs])), 2),
                              "kloroz_ort": round(float(np.mean([r["v3_kloroz"] for r in rs])), 2),
                              "hastalikli_tahmin_orani": round(float(np.mean([r["v3 (onerilen)"] >= e3 for r in rs])), 3)})
        csv_yaz(OUT / "h3_tum_veri_sinif_bazinda.csv", sinif_tab)
        m = next(x for x in ttab if x["yontem"] == "v3 (onerilen)")
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        ax.imshow(cm, cmap="Blues")
        for i_ in range(2):
            for j_ in range(2):
                ax.text(j_, i_, str(cm[i_, j_]), ha="center", va="center",
                        color="white" if cm[i_, j_] > cm.max() / 2 else "black", fontsize=12)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Saglikli", "Hastalikli"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Saglikli", "Hastalikli"])
        ax.set_xlabel("Tahmin"); ax.set_ylabel("Gercek")
        ax.set_title(f"Tum veri (n={m['test_n']}) | dogruluk %{100*m['dogruluk']:.1f}", fontsize=9)
        plt.tight_layout(); plt.savefig(OUT / "sekil_karisiklik_matrisi_tum_veri.png", dpi=170); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mod", choices=["secim_test", "h1", "h2", "h3", "hepsi"])
    ap.add_argument("--tum", action="store_true", help="h1 ve h3: tum veride de calistir")
    ap.add_argument("--h3_n", type=int, default=400)
    a = ap.parse_args()
    if a.mod == "secim_test":
        mod_secim_test(a)
        return
    t0 = time.time()
    if a.mod in ("h1", "hepsi"):
        mod_h1(a)
    if a.mod in ("h2", "hepsi"):
        mod_h2(a)
    if a.mod in ("h3", "hepsi"):
        mod_h3(a)
    print(f"Bitti ({time.time() - t0:.0f} sn). Sonuclar: {OUT}/")


if __name__ == "__main__":
    main()
