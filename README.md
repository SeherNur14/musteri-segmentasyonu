# Müşteri Segmentasyonu (UCI Wholesale Customers)

## Problem
Bir toptan satış firmasının 440 müşterisini yıllık harcama davranışlarına göre
K-Means ile kümelemek, her kümenin kimlerden oluştuğunu orijinal birimlerde
yorumlamak ve her gruba bir pazarlama önerisi sunmak.

## Veri
UCI Wholesale Customers veri seti: 440 müşteri, 8 sütun. Eksik değer ve tekrar eden satır yok.
- Modele giren 6 harcama sütunu: Fresh, Milk, Grocery, Frozen, Detergents_Paper, Delicassen
- Modele girmeyen Channel (Horeca / Perakende) ve Region sütunları, sonuçları doğrulamak için kullanıldı.

Kaynak: https://archive.ics.uci.edu/dataset/292/wholesale+customers

## Çalıştırma
1. Gerekli paketleri kur: `pip install -r requirements.txt`
2. Veri dosyasını `data/Wholesale customers data.csv` olarak koy (yoksa kod UCI'den indirir).
3. Çalıştır: `python musteri_segmentasyonu.py`

Tüm tablo ve grafikler `outputs/` klasörüne yazılır. (Windows'ta birden fazla Python varsa `py -3.12 musteri_segmentasyonu.py` kullanılabilir.)

## Yöntem
1. **Veri kontrolü ve EDA:** Eksik/tekrar kontrolü, ortalama, medyan, çarpıklık ve varyans payı.
   Harcama sütunları sağa çarpık (çarpıklık 2,56 ile 11,15 arası) ve Fresh ile Grocery
   toplam varyansın yaklaşık %70'ini taşıyor (%44,56 ve %25,16).
2. **Ölçekleme:** `log1p` + `StandardScaler`. Log dönüşümü çarpıklığı azaltır, standartlaştırma
   büyük birimli sütunların mesafeyi domine etmesini engeller.
3. **K-Means:** `k-means++`, `n_init=10`, `random_state=42`.
4. **k seçimi:** k=2..10 için Elbow (inertia) ve Silhouette, ayrıca 5 farklı rastgele
   başlangıçla ARI kararlılık testi.
5. **Görselleştirme:** PCA ile 2 boyuta indirgenmiş küme grafiği.
6. **Yorumlama:** Küme ortalamaları ham birimlerde hesaplandı, Channel ile çapraz tablo yapıldı.
7. **Bonus:** Ölçeklemesiz, StandardScaler ve log1p + StandardScaler karşılaştırması.

## Sonuçlar (k=3)
Silhouette 0,2594. ARI kararlılığı ortalama 0,982, en düşük 0,962.

| Küme | Müşteri | Perakende oranı | Ad |
|---|---|---|---|
| 0 | 213 (%48,4) | %1,4 | Taze ve donmuş ağırlıklı Horeca |
| 1 | 147 (%33,4) | %61,9 | Yüksek hacimli geniş sepet |
| 2 | 80 (%18,2) | %60,0 | Bakkaliye ve temizlik odaklı, taze almayan |

- Küme 0, Channel bilgisi modele verilmemesine rağmen neredeyse tamamen Horeca (210 Horeca, 3 Perakende).
- Küme 1 ve 2'de Horeca ve Perakende karışık. Harcama davranışı Channel etiketiyle tek başına açıklanmıyor.
- k=4 denendi: Silhouette 0,1885'e düştü, en düşük ARI 0,783 oldu. Bu yüzden k=3 seçildi.

Bonus karşılaştırma (k=3):

| Yöntem | Küme boyutları | Silhouette |
|---|---|---|
| Ölçeklemesiz | 330/60/50 | 0,4784 |
| StandardScaler | 393/45/2 | 0,5483 |
| log1p + StandardScaler | 213/147/80 | 0,2594 |

StandardScaler'da bir küme yalnızca 2 müşteriden oluşuyor. Yüksek Silhouette uç değerlerin
ayrı kümeye atılmasından geliyor, daha iyi bir segmentasyondan değil.

![Elbow ve Silhouette](outputs/elbow_silhouette.png)
![PCA](outputs/kume_pca_grafigi.png)
![Akış şeması](akis_semasi.png)

Küme profilleri: `outputs/segment_profil_tablosu.csv`. Pazarlama önerileri: `outputs/oneri_raporu.md`.

## Sınırlılıklar
1. Silhouette 0,26 düşük-orta bir değer. PCA grafiğinde kümelerin sınırları iç içe,
   yani müşteri grupları keskin ayrılmıyor.
2. K-Means küresel ve benzer boyutlu kümeler varsayar. Harcama dağılımı sürekli ve çarpık olduğu için bu varsayım tam sağlanmıyor.
3. Elbow grafiğinde net bir dirsek yok, k seçimi Silhouette ve kararlılık yorumuna dayanıyor.
4. Veri yalnızca 440 müşteri ve tek bir döneme ait, zaman bilgisi yok. Sonuçlar başka müşteri kitlelerine genellenemeyebilir.
5. Pazarlama önerileri veriden çıkan profillere dayanan taslak önerilerdir, gerçek bir kampanyayla test edilmedi.