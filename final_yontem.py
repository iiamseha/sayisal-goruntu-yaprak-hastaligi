"""
MYAZ351 - Final: Onerilen yontemin son hali (v3) ve temel (baseline) yontemler.

Onerilen yontem (v3)
  1) Yaprak maskesi: v2 (arka plan modeli + a*b* farki + Otsu) +
     HISTEREZIS: dusuk esigi gecen VE kahverengi/sari yone kayan (golge degil) ve
     cekirdek yapraga bagli bolgeler eklenir -> kurumus doku maskeye girer.
  2) Hastalikli bolge: H2 yontemi (yonlu renk kaymasi + Otsu, L black-hat).
  3) Kloroz ayrimi: b* belirgin artan ama a* az degisen pikseller (yaygin sararma)
     lezyondan ayrilir, ayri raporlanir.
  4) Histerezisle eklenen kurumus doku lezyon sayilir.
  5) Halka seklindeki lekelerin ici doldurulur; kucuk bilesenler elenir.

Temel yontemler
  B1) HSV ton esigi: yaprak icinde tonu yesil araliginin (35-85) disinda kalan
      doygun pikseller hastalikli sayilir (yesil piksel maskeleme yaklasimi [2]).
  B2) K-means renk kumeleme: yaprak icindeki pikseller L*a*b* uzayinda 3 kumeye
      ayrilir; a* ortalamasi en yuksek kume hastalikli sayilir.
"""
import cv2
import numpy as np

from hafta1_yaprak_maskesi import on_isleme, en_buyuk_bilesen, delik_doldur, yaprak_maskesi_v2
from hafta2_hastalik import hastalik_maskesi

SIDDET_ESIKLERI = (5.0, 25.0)   # hafif < %5 <= orta < %25 <= siddetli


# ----------------------------------------------------------------------------
# 1) Yaprak maskesi v3 (histerezis)
# ----------------------------------------------------------------------------
def yaprak_maskesi_v3(bgr, kenar=8, zayif_oran=0.5, yon_min=4.0, kurum_min=40):
    blur, iyi = on_isleme(bgr)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    km = np.zeros((h, w), bool)
    km[:kenar] = km[-kenar:] = True
    km[:, :kenar] = km[:, -kenar:] = True
    bg = np.median(lab[km], axis=0)
    if np.mean(lab[km][:, 1] < 120) > 0.6:          # yaprak tum kareyi kapliyor
        m = np.full((h, w), 255, np.uint8)
        z = np.zeros((h, w), np.uint8)
        return {"maske": m, "cekirdek": m, "kurumus": z, "fark": z, "otsu_esik": 0.0}

    fark = np.sqrt((lab[..., 1] - bg[1]) ** 2 + (lab[..., 2] - bg[2]) ** 2)
    f8 = cv2.normalize(fark, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    t, guclu = cv2.threshold(f8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def temizle(m):
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k7, iterations=2)
        m = delik_doldur(m)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k7, iterations=1)
        m = en_buyuk_bilesen(m)
        return delik_doldur(m)

    cekirdek = temizle(guclu)
    # Histerezis: zayif aday = dusuk esik VE kahverengi/sari yone kayma (golge griye/maviye kayar)
    yon = (lab[..., 1] - bg[1]) + (lab[..., 2] - bg[2])
    zayif = ((f8 > zayif_oran * t) & (yon > yon_min)).astype(np.uint8) * 255
    zayif = cv2.morphologyEx(zayif, cv2.MORPH_OPEN, k5)
    birlesim = cv2.bitwise_or(zayif, cekirdek)
    _, et = cv2.connectedComponents(birlesim, connectivity=8)
    ids = np.unique(et[cekirdek > 0])
    ids = ids[ids > 0]
    m = temizle(np.isin(et, ids).astype(np.uint8) * 255)

    # cekirdekte olmayan, yeterince buyuk ek bolgeler = kurumus doku
    ek = cv2.bitwise_and(m, cv2.bitwise_not(cv2.dilate(cekirdek, k5)))
    ek = cv2.morphologyEx(ek, cv2.MORPH_OPEN, k5)
    n, et2, st, _ = cv2.connectedComponentsWithStats(ek, 8)
    tut = np.zeros(n, bool)
    tut[1:] = st[1:, cv2.CC_STAT_AREA] >= kurum_min
    kurumus = np.where(tut[et2], 255, 0).astype(np.uint8)
    return {"maske": m, "cekirdek": cekirdek, "kurumus": kurumus, "fark": f8, "otsu_esik": float(t)}


# ----------------------------------------------------------------------------
# 2-5) Hastalikli bolge v3
# ----------------------------------------------------------------------------
def _saglikli_ref(lab, ic):
    a, b = lab[..., 1], lab[..., 2]
    av = a[ic]
    sec = av <= np.percentile(av, 40)
    return np.median(av[sec]), np.median(b[ic][sec])


def kloroz_maskesi(bgr, ic, a_max=8.0, b_min=12.0):
    """Yaygin sararma: saglikli renge gore b* > +12 artar, a* < +8 degisir."""
    if ic.sum() < 50:
        return np.zeros(ic.shape, bool)
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    ra, rb = _saglikli_ref(lab, ic)
    return ((lab[..., 1] - ra) < a_max) & ((lab[..., 2] - rb) > b_min) & ic


def siddet_duzeyi(oran):
    if oran < SIDDET_ESIKLERI[0]:
        return "hafif"
    return "orta" if oran < SIDDET_ESIKLERI[1] else "siddetli"


def hastalik_v3(bgr, histerezis=True, leke_doldur=True, kloroz_ayir=True, kurumus_ekle=True,
                min_alan=12, **kw):
    y = yaprak_maskesi_v3(bgr) if histerezis else yaprak_maskesi_v2(bgr)
    r = hastalik_maskesi(bgr, yaprak=y["maske"], **kw)
    yaprak = r["yaprak"]
    ic = yaprak > 0
    lez = r["maske"] > 0
    klor = np.zeros_like(lez)
    if kloroz_ayir:
        klor = kloroz_maskesi(bgr, ic)
        lez &= ~klor
        # raporlanan kloroz: yapraktaki tum yaygin sararma (gurultu acma ile temizlenir)
        klor = cv2.morphologyEx(klor.astype(np.uint8), cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        klor &= ~lez
    if kurumus_ekle and histerezis:
        lez |= y["kurumus"] > 0
    lm = cv2.morphologyEx(lez.astype(np.uint8) * 255, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, et, st, _ = cv2.connectedComponentsWithStats(lm, 8)
    tut = np.zeros(n, bool)
    tut[1:] = st[1:, cv2.CC_STAT_AREA] >= min_alan
    lm = np.where(tut[et], 255, 0).astype(np.uint8)
    if leke_doldur:
        lm = cv2.bitwise_and(delik_doldur(lm), yaprak)
    km = klor.astype(np.uint8) * 255
    alan = max(1, int(ic.sum()))
    lo = 100.0 * (lm > 0).sum() / alan
    return {"lezyon": lm, "kloroz": km, "yaprak": yaprak,
            "kurumus": y.get("kurumus", np.zeros_like(lm)),
            "renk": r["renk"], "koyu": r["koyu"], "fark": r["fark"], "bh": r["bh"],
            "lezyon_oran": lo, "kloroz_oran": 100.0 * (km > 0).sum() / alan,
            "leke": int(tut.sum()), "siddet": siddet_duzeyi(lo)}


# ----------------------------------------------------------------------------
# Temel yontemler
# ----------------------------------------------------------------------------
def _sonuc(m, yaprak):
    m = cv2.bitwise_and(m, yaprak)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    alan = max(1, int((yaprak > 0).sum()))
    return {"lezyon": m, "yaprak": yaprak, "lezyon_oran": 100.0 * (m > 0).sum() / alan}


def temel_hsv(bgr, yaprak=None, ton=(35, 85), s_min=40):
    """B1: yesil ton araliginin disindaki doygun pikseller hastalikli."""
    if yaprak is None:
        yaprak = yaprak_maskesi_v2(bgr)["maske"]
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    H, S = hsv[..., 0], hsv[..., 1]
    m = (((H < ton[0]) | (H > ton[1])) & (S > s_min)).astype(np.uint8) * 255
    return _sonuc(m, yaprak)


def temel_kmeans(bgr, yaprak=None, k=3, seed=0):
    """B2: yaprak pikselleri L*a*b*'de k kumeye; en yuksek a* ortalamali kume hastalikli."""
    if yaprak is None:
        yaprak = yaprak_maskesi_v2(bgr)["maske"]
    ic = yaprak > 0
    if ic.sum() < k * 10:
        return _sonuc(np.zeros_like(yaprak), yaprak)
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2LAB)
    X = lab[ic].astype(np.float32)
    cv2.setRNGSeed(seed)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lab_id, mer = cv2.kmeans(X, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    hedef = int(np.argmax(mer[:, 1]))
    m = np.zeros(yaprak.shape, np.uint8)
    m[ic] = np.where(lab_id.ravel() == hedef, 255, 0)
    return _sonuc(m, yaprak)
