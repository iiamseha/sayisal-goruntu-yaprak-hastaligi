# Yaprak Görüntülerinde Hastalıklı Bölge Tespiti ve Şiddet Ölçümü

**MYAZ351 – Sayısal Görüntü İşleme dönem projesi** · Safa Aslan

Renk uzayı dönüşümleri, Otsu eşikleme ve morfolojik işlemlerle tek bir yaprak fotoğrafından
hastalıklı bölgeleri bulan ve hastalık şiddetini yüzde olarak hesaplayan, **eğitim verisi ve GPU
gerektirmeyen** klasik bir görüntü işleme sistemi.

## Yöntem

**1. Yaprak maskesi (`hafta1_yaprak_maskesi.py`)**
- Gauss filtresi + L kanalında CLAHE
- Arka plan rengi görüntü kenarlarının medyanından tahmin edilir
- L\*a\*b\* uzayında arka plana **a\*b\* (renk tonu) uzaklığı** + Otsu eşikleme. Parlaklık kullanılmadığı için gölgeden etkilenmez.
- Morfolojik kapama/açma, en büyük bağlantılı bileşen, delik doldurma

**2. Hastalıklı bölge (`hafta2_hastalik.py`)**
- Yaprağın kendi sağlıklı rengi: en yeşil %40 pikselin a\*, b\* medyanı
- **Yönlü renk kayması** `d = Δa* + 0.5·Δb*` + Otsu: kahverengi/sarı lekeler bulunur, parlama ve yansımalar elenir
- Küçük koyu lekeler: L kanalında **morfolojik black-hat** (15×15)
- Morfolojik temizleme, bağlantılı bileşen analizi, leke sayısı ve hastalık oranı (%)

## Sonuçlar

| Hedef | Ölçüt | Sonuç |
|---|---|---|
| H1 – Yaprak maskesi (100 test görüntüsü, 37 sınıf) | Ortalama IoU | **0,942** (ilk sürüm: 0,663) |
| H2 – Hastalıklı bölge (15 elle etiketli görüntü) | Ortalama Dice (hedef ≥ 0,75) | 0,502, **hedef sağlanamadı** |
| H2 – Leke düzeyi | Bulunan elle işaretli leke / doğru tahmin | %84,8 (151/178) / %68,6 (164/239) |
| H3 – Sağlıklı/hastalıklı ayrımı (ön analiz, 100 görüntü) | Doğruluk (%1 eşik) | %88 |
| İşlem süresi | CPU | ~3–4 ms / görüntü |

Tüm H2 sayıları `python hafta2_hastalik.py degerlendir` ile üretilir (`sonuclar_hafta2/ozet.txt`).

**H2 hata analizi (neden hedefin altında?)**
- Elle işaretlenen hastalıklı alanın ortalama %13,2'si (en fazla %63,6) yaprak maskesinin dışında kalıyor: tamamen kurumuş koyu doku arka plana benzediği için maskeye girmiyor. Yalnızca maske içi değerlendirildiğinde Dice 0,543 oluyor.
- Yanlış pozitif piksellerin ortalama %47,9'u sarı tonlu: yöntem yaygın sararmayı (kloroz) hastalık sayıyor, elle etiketlerde ise yalnızca lekeler işaretli.
- Lekeler küçük olduğu için birkaç piksellik sınır farkı Dice'ı belirgin biçimde düşürüyor; leke düzeyindeki başarı daha yüksek.
- Bilinen sınırlamalar: beyaz külleme (powdery mildew) lekeleri yakalanmıyor; parlak yüzeyli sağlıklı yapraklarda yanlış alarm görülebiliyor.

## Kurulum ve kullanım

```bash
pip install -r gereksinimler.txt

# Veri seti (yalnızca renkli ve segmente klasörler)
git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset
cd PlantVillage-Dataset && git sparse-checkout set raw/color raw/segmented && cd ..

# H1: yaprak maskesi değerlendirmesi
python hafta1_yaprak_maskesi.py --color PlantVillage-Dataset/raw/color --segmented PlantVillage-Dataset/raw/segmented --n 100 --yontem v2

# H2: hastalıklı bölge
python hafta2_hastalik.py kontrol       # sınıf bazında eşleşen görüntü sayıları
python hafta2_hastalik.py secim         # elle etiketlenecek 15 görüntüyü seçer
python etiketle.py                      # elle maske boyama aracı
python hafta2_hastalik.py degerlendir   # Dice / IoU / şiddet hatası
python hafta2_hastalik.py toplu         # 100 test görüntüsünde hastalık oranları
```

## Klasörler

| Klasör / dosya | İçerik |
|---|---|
| `hafta1_yaprak_maskesi.py` | Ön işleme, yaprak maskesi (v1 ve v2), IoU değerlendirmesi |
| `hafta2_hastalik.py` | Hastalıklı bölge segmentasyonu ve değerlendirme |
| `etiketle.py` | Referans maskeleri elle hazırlamak için OpenCV boyama aracı |
| `etiketleme/` | 15 görüntü ve elle hazırlanmış referans hastalık maskeleri |
| `sonuclar_hafta1/`, `sonuclar_hafta1_v2/`, `sonuclar_hafta2/` | Özetler, CSV tabloları ve şekiller |

## Veri seti

D. P. Hughes ve M. Salathé, “An open access repository of images on plant health to enable the
development of mobile disease diagnostics,” arXiv:1511.08060, 2015.
Veri seti bu depoya dahil değildir.
