"""
H3 ek deneyi: tek esik yerine ogrenilen karar katmani.

final_degerlendirme.py h3 --tum ile uretilen sonuclar_final/h3_tum_veri.csv dosyasindaki
goruntu basina ozellikler (B1 orani, v2 orani, v3 lezyon orani, v3 kloroz orani, leke sayisi)
kullanilarak saglikli/hastalikli siniflandiricisi egitilir.

Protokol: siniflara gore tabakali 5 farkli rastgele %70 egitim / %30 test bolmesi
(seed 0-4). Test bolmesi egitimde hic kullanilmaz. Ortalama +- standart sapma raporlanir.
Kontroller: (1) "yalnizca bitki turu" tabani (goruntu bilgisi kullanmaz); (2) yalnizca hem
saglikli hem hastalikli ornegi olan 9 turde degerlendirme (PlantVillage'da bazi turlerin tek
sinifi oldugu icin tur bilgisi etiketi tek basina ele verebilir).

Kullanim: python h3_ogrenme.py
"""
import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

OUT = Path("sonuclar_final")
OZ = ["B1 HSV ton esigi", "v2 (2. ara rapor)", "v3 (onerilen)", "v3_kloroz", "v3_leke"]


def yukle():
    with open(OUT / "h3_tum_veri.csv", encoding="utf-8-sig") as f:
        r = list(csv.DictReader(f, delimiter=";"))
    X = np.array([[float(x[k]) for k in OZ] for x in r])
    X[:, 4] = np.log1p(X[:, 4])
    tur = np.array([x["sinif"].split("___")[0] for x in r])
    y = np.array([int(x["gercek"]) for x in r])
    sinif = np.array([x["sinif"] for x in r])
    return X, tur, y, sinif


def model(ad):
    sayisal = list(range(len(OZ)))
    if ad == "Esik (v3 lezyon orani)":
        return None
    if ad == "Lojistik regresyon (ozellikler)":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    on = ColumnTransformer([("s", StandardScaler(), sayisal),
                            ("t", OneHotEncoder(handle_unknown="ignore"), [len(OZ)])])
    if ad == "Lojistik regresyon (ozellikler + bitki turu)":
        return make_pipeline(on, LogisticRegression(max_iter=4000))
    if ad == "Rastgele orman (ozellikler)":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=0)
    if ad == "Rastgele orman (ozellikler + bitki turu)":
        on2 = ColumnTransformer([("s", "passthrough", sayisal),
                                 ("t", OneHotEncoder(handle_unknown="ignore"), [len(OZ)])])
        return make_pipeline(on2, RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                                         n_jobs=-1, random_state=0))


def main():
    X, tur, y, sinif = yukle()
    Xt = np.empty((len(X), len(OZ) + 1), dtype=object)
    Xt[:, :len(OZ)] = X
    Xt[:, len(OZ)] = tur
    adlar = ["Yalnizca bitki turu (goruntu bilgisi yok)", "Esik (v3 lezyon orani)", "Lojistik regresyon (ozellikler)",
             "Rastgele orman (ozellikler)", "Lojistik regresyon (ozellikler + bitki turu)",
             "Rastgele orman (ozellikler + bitki turu)"]
    sonuc = {a: [] for a in adlar}
    karma_tur = {t_ for t_ in np.unique(tur) if 0 < np.mean(y[tur == t_]) < 1}
    karma = np.array([t_ in karma_tur for t_ in tur])
    sonuc_k = {a: [] for a in adlar}
    cm_son, sinif_hata = None, {}
    for seed in range(5):
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=sinif, random_state=seed)
        for a in adlar:
            m = model(a)
            if a.startswith("Yalnizca bitki turu"):
                cogu = {t_: np.mean(y[tr][tur[tr] == t_]) for t_ in np.unique(tur[tr])}
                pr = np.array([cogu.get(t_, 1.0) for t_ in tur[te]])
                p = (pr >= 0.5).astype(int)
            elif m is None:   # esik egitim bolmesinde secilir
                s_tr, s_te = X[tr, 2], X[te, 2]
                aday = np.unique(np.round(s_tr, 2))
                t = max(aday, key=lambda t: np.mean((s_tr >= t) == y[tr]))
                p, pr = (s_te >= t).astype(int), s_te
            else:
                Xa = Xt if "turu" in a else X
                m.fit(Xa[tr] if "turu" in a else X[tr], y[tr])
                pr = m.predict_proba(Xa[te])[:, 1]
                p = (pr >= 0.5).astype(int)
            sonuc[a].append([accuracy_score(y[te], p), precision_score(y[te], p), recall_score(y[te], p),
                             f1_score(y[te], p), np.mean(p[y[te] == 0] == 0), roc_auc_score(y[te], pr)])
            k = karma[te]
            yk, pk, prk = y[te][k], p[k], pr[k]
            sonuc_k[a].append([accuracy_score(yk, pk), precision_score(yk, pk), recall_score(yk, pk),
                               f1_score(yk, pk), np.mean(pk[yk == 0] == 0), roc_auc_score(yk, prk)])
            if seed == 0 and a == adlar[-1]:
                cm_son = confusion_matrix(y[te], p)
                for s in np.unique(sinif[te]):
                    k = sinif[te] == s
                    sinif_hata[s] = float(np.mean(p[k] == y[te][k]))
    sat = []
    for kume, S in (("tum test bolmesi", sonuc), (f"yalnizca karma turler ({len(karma_tur)} tur)", sonuc_k)):
      for a in adlar:
        v = np.array(S[a])
        r = {"kume": kume, "yontem": a}
        for j, k in enumerate(["dogruluk", "kesinlik", "duyarlilik", "f1", "ozgulluk", "auc"]):
            r[k] = f"{v[:, j].mean():.4f} +- {v[:, j].std():.4f}"
        sat.append(r)
        print(r)
    print("Karma turler:", sorted(karma_tur))
    oran = np.mean(y)
    print(f"Cogunluk sinifi tabani (hep 'hastalikli'): dogruluk {oran:.4f}")
    with open(OUT / "h3_ogrenme_ozet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(sat[0]), delimiter=";")
        w.writeheader(); w.writerows(sat)
    with open(OUT / "h3_ogrenme_sinif_bazinda.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["sinif", "dogruluk (seed 0, rastgele orman)"])
        for s, v in sorted(sinif_hata.items(), key=lambda kv: kv[1]):
            w.writerow([s, round(v, 4)])
    print("Karisiklik matrisi (seed 0, RF):", cm_son.tolist())
    print("En zor 8 sinif:", sorted(sinif_hata.items(), key=lambda kv: kv[1])[:8])


if __name__ == "__main__":
    main()
