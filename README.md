# Yaprak Görüntülerinde Hastalıklı Bölge Tespiti ve Şiddet Ölçümü

**MYAZ351 – Sayısal Görüntü İşleme dönem projesi** · Safa Aslan

Tek bir yaprak fotoğrafından yaprağı arka plandan ayıran, hastalıklı bölgeleri bulan ve hastalık
şiddetini yüzde olarak hesaplayan klasik bir görüntü işleme yöntemi. **Eğitim verisi ve GPU
gerektirmez** (segmentasyon ve tek eşikli karar); görüntü başına yaklaşık 12 ms'de çalışır. Yalnızca isteğe bağlı karar katmanı (`h3_ogrenme.py`) etiketli veriyle eğitilir.

## Yöntem (v3, `final_yontem.py`)

1. **Ön işleme:** 5×5 Gauss filtresi, L kanalında CLAHE.
2. **Yaprak maskesi:** Arka plan rengi kenar piksellerinin medyanından alınır. L\*a\*b\* uzayında arka plana
   **a\*b\* (renk tonu) uzaklığı** + Otsu ile çekirdek yaprak bulunur. **Yönlü histerezis**, düşük eşiği geçen ve
   kahverengi/sarı yöne kaymış bölgeleri ekler (kurumuş doku girer, gölge girmez). Ardından morfolojik
   temizleme uygulanır.
3. **Hastalıklı bölge:** Yaprağın kendi sağlıklı rengine göre **yönlü renk kayması**
   `max(0, Δa* + 0.5·Δb*)` + Otsu kullanılır (parlama ve yansıma elenir). Küçük koyu lekeler L kanalında
   **morfolojik black-hat** ile bulunur.
4. **Kloroz** (yaygın sararma) lekeden ayrılarak ayrı ölçülür. Kurumuş doku lezyon sayılır ve lekelerin içi
   doldurulur.
5. **Çıktılar:** lezyon %, kloroz %, leke sayısı, şiddet düzeyi (hafif < %5 ≤ orta < %25 ≤ şiddetli),
   sağlıklı/hastalıklı kararı.

Temel yöntemler: **B1** HSV ton eşiği (yeşil piksel maskeleme), **B2** K-means (k = 3, L\*a\*b\*).

## Sonuçlar (final)

Parametreler yalnızca geliştirme görüntülerinde ayarlandı. H2'nin 15 test görüntüsü, H3'ün 400 test görüntüsü ve tüm veri ölçümleri yöntem dondurulduktan sonra bir kez yapıldı. H1'in 100 görüntülük testi sürüm karşılaştırmalarında tekrar kullanıldığı için H1'de asıl kanıt tüm verideki 0,939'dur.

| Hedef | Ölçüt | Sonuç | Durum |
|---|---|---|---|
| H1 – Yaprak maskesi | Ort. IoU ≥ 0,90 | **0,939** (54.305 görüntünün tamamı); 0,943 (100 görüntü) | ✅ |
| H2 – Hastalıklı bölge | Ort. Dice ≥ 0,75 (15 yeni test görüntüsü) | 0,537 (B1: 0,527; B2: 0,172; v2: 0,525) | ❌ |
| H3 – Şiddet | Ortalama mutlak hata ≤ 5 yüzde puanı | **4,85** (B1: 7,81; v2: 5,40) | ✅ |
| H3 – Sağlıklı/hastalıklı | Doğruluk ≥ %85 | Tek eşik %80,0 (400 test) · rastgele orman %89,8 (9 karma tür, %30 test bölmeleri) | Kısmen |
| H4 – Prototip | < 1 sn/görüntü | ~12 ms, `demo.py` | ✅ |

**Öğrenilen karar katmanı** (`h3_ogrenme.py`; tabakalı 5 × %70/%30 bölme, ortalama ± std):

| Karar | Doğruluk (tümü) | Doğruluk (her iki sınıfı olan 9 tür) |
|---|---|---|
| Yalnızca bitki türü (görüntü bilgisi yok) | %86,2 | %81,2 |
| Tek eşik (v3 lezyon oranı) | %78,6 ± 0,2 | %84,7 ± 0,3 |
| Rastgele orman (görüntü özellikleri) | %86,0 ± 0,4 | %89,8 ± 0,4 |
| Rastgele orman (özellik + tür) | %96,7 ± 0,1 | %95,5 ± 0,1 |

Bu sonuçlar 400 görüntülük testten değil, tüm verinin %30'luk test bölmelerinden gelir. PlantVillage'da bazı
türlerin tek bir sınıfı olduğu için tür bilgisi etiketi kısmen ele verir: görüntüye hiç bakmayan tahmin tüm
veride %86,2 verir. Bu yüzden asıl kanıt 9 karma türdeki karşılaştırmadır (yalnızca tür %81,2 → görüntü
özellikleri %89,8). En iyi modelde bile sağlıklı domateslerin yalnızca %44,7'si doğru tanınır. Aynı yaprağın
birden fazla fotoğrafı farklı bölmelere düşmüş olabileceğinden öğrenilen modellerin sonuçları iyimser olabilir.

**Bilinen sınırlılıklar:** Leke oluşturmayan hastalıklar (külleme, turunçgil yeşillenmesi, viral mozaik)
lezyon oranıyla yakalanamaz. Parlak yüzeyli sağlıklı yapraklarda (yaban mersini, elma) yanlış alarm olur.
PlantVillage referans maskelerinin bir kısmı hatalıdır. Görüntüler kontrollü düz zeminde çekilmiştir.

## Kurulum ve kullanım

```bash
pip install -r gereksinimler.txt

# Veri seti (yalnızca renkli ve segmente klasörler)
git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset
cd PlantVillage-Dataset && git sparse-checkout set raw/color raw/segmented && cd ..

# Tek görüntü veya klasör analizi
python demo.py yaprak.jpg

# Final deneyleri (H1, H2, H3; --tum: veri kümesinin tamamı)
python final_degerlendirme.py hepsi --tum
python h3_ogrenme.py

# Elle etiketleme aracı
python etiketle.py --klasor etiketleme_test
```

## Dosyalar

| Dosya / klasör | İçerik |
|---|---|
| `final_yontem.py` | Önerilen yöntem (v3) ve temel yöntemler (B1, B2) |
| `final_degerlendirme.py` | Final deneyleri: H1, H2 (ablasyon dahil), H3 |
| `h3_ogrenme.py` | Öğrenilen karar katmanı (ek deney) |
| `demo.py` | Tek görüntü / klasör analizi ve görsel çıktı |
| `etiketle.py` | Referans hastalık maskesi boyama aracı |
| `hafta1_yaprak_maskesi.py`, `hafta2_hastalik.py` | Ara rapor sürümleri (v1, v2) |
| `etiketleme/` (geliştirme), `etiketleme_test/` (test) | 30 elle hazırlanmış referans maske |
| `sonuclar_final/` | Tüm final tabloları (CSV) ve şekiller |

## Veri seti

D. P. Hughes ve M. Salathé, “An open access repository of images on plant health to enable the
development of mobile disease diagnostics,” arXiv:1511.08060, 2015. Veri seti bu depoya dahil değildir.
