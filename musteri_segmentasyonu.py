"""
Müşteri Segmentasyonu - UCI Wholesale Customers
COMMIT 2: Keşifsel veri analizi (EDA) + ölçeklemesiz / ölçeklemeli K-Means karşılaştırması

Çalıştırma : python musteri_segmentasyonu.py
Çıktılar   : outputs/ klasörü
"""
#KÜTÜPHANELER VE SABİTLER
import os  # klasör ve dosya işlemleri için

import matplotlib  # grafik kütüphanesinin ana paketi

matplotlib.use("Agg")  # ekran açmadan grafiği doğrudan PNG dosyasına çizer
import matplotlib.pyplot as plt  # grafik çizme arayüzü
import numpy as np  # sayısal işlemler (log dönüşümü, diziler)
import pandas as pd  # tablo (DataFrame) işlemleri
from sklearn.cluster import KMeans  # K-Means kümeleme algoritması
from sklearn.metrics import adjusted_rand_score  # iki kümelemenin benzerlik ölçüsü
from sklearn.metrics import silhouette_score  # küme kalitesi ölçüsü (-1 ile 1 arası)
from sklearn.preprocessing import StandardScaler  # z-skoru ölçekleme

RANDOM_STATE = 42  # rastgelelik sabit kalsın, her çalıştırmada aynı sonuç çıksın
K_BONUS = 4  # bonus karşılaştırmada kullanılan GEÇİCİ küme sayısı (Commit 3'te k_opt olacak)
DATA_PATH = os.path.join("data", "Wholesale customers data.csv")  # yerel veri dosyasının yolu
DATA_URL = (  # yerel dosya yoksa indirilecek resmi UCI bağlantısı
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00292/Wholesale%20customers%20data.csv"
)
OUT_DIR = "outputs"  # tüm çıktıların yazılacağı klasör
SPENDING_COLS = [  # kümelemeye girecek 6 harcama sütunu (Channel ve Region HARİÇ)
    "Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen",
]

os.makedirs(OUT_DIR, exist_ok=True)  # outputs klasörü yoksa oluştur, varsa hata verme

# VERİ OKUMA
def load_data():
    """Önce yerel CSV'yi okur; yoksa UCI'den indirip yerele kaydeder."""
    if os.path.exists(DATA_PATH):  # yerel dosya var mı?
        print(f"Veri yerel dosyadan okundu: {DATA_PATH}")  # bilgi mesajı
        return pd.read_csv(DATA_PATH)  # CSV'yi tabloya çevirip döndür
    print("Yerel dosya bulunamadı, UCI'den indiriliyor...")  # bilgi mesajı
    df = pd.read_csv(DATA_URL)  # veriyi internetten oku
    os.makedirs("data", exist_ok=True)  # data klasörünü hazırla
    df.to_csv(DATA_PATH, index=False)  # internet kesilirse diye yerele kaydet
    return df  # tabloyu döndür

# KEŞİFSEL VERİ ANALİZİ (EDA)
def run_eda(df):
    """Veri kalitesini kontrol eder ve özet istatistik tablosunu kaydeder."""
    print("\n=== VERİ KALİTE KONTROLÜ ===")  # başlık yazdır
    print("Satır, sütun sayısı:", df.shape)  # (440, 8) çıkması beklenir
    print("Eksik değerler:\n", df.isnull().sum().to_string())  # sütun başına eksik değer sayısı
    print("Tekrarlanan satır sayısı:", df.duplicated().sum())  # birebir aynı satır sayısı
    print("Channel dağılımı:\n", df["Channel"].value_counts().sort_index().to_string())  # 1=HoReCa, 2=Retail
    print("Region dağılımı:\n", df["Region"].value_counts().sort_index().to_string())  # 1,2,3 bölgeleri

    spend = df[SPENDING_COLS]  # sadece 6 harcama sütununu seç
    ozet = spend.describe().T  # ortalama, medyan, min, max vb.; .T ile sütunlar satıra çevrilir
    ozet["carpiklik"] = spend.skew()  # çarpıklık: 1'den büyükse veri güçlü şekilde sağa çarpıktır
    ozet["degisim_katsayisi"] = spend.std() / spend.mean()  # göreli yayılım = standart sapma / ortalama
    ozet["varyans_payi_yuzde"] = 100 * spend.var() / spend.var().sum()  # her sütunun toplam varyanstaki yüzdesi
    ozet = ozet.round(2)  # tüm değerleri 2 ondalığa yuvarla
    ozet.to_csv(os.path.join(OUT_DIR, "eda_ozet.csv"), encoding="utf-8")  # tabloyu CSV'ye kaydet

    print("\n=== HARCAMA SÜTUNLARI ÖZETİ ===")  # başlık yazdır
    print(ozet[["mean", "50%", "max", "carpiklik", "varyans_payi_yuzde"]].to_string())  # önemli sütunları göster

# K-MEANS YARDIMCI FONKSİYONU
def fit_kmeans(X, k):
    """K-Means eğitir; kümeleri büyükten küçüğe yeniden numaralandırır."""
    model = KMeans(
        n_clusters=k,  # kaç küme çıkarılacak
        init="k-means++",  # başlangıç merkezlerini birbirinden uzak seç (akıllı başlangıç)
        n_init=10,  # 10 farklı başlangıç dene, en düşük inertia'lı olanı al
        random_state=RANDOM_STATE,  # sonuç tekrarlanabilir olsun
    )
    labels = model.fit_predict(X)  # modeli eğit ve her müşteriye küme numarası ata
    order = pd.Series(labels).value_counts().index  # kümeleri büyükten küçüğe sırala
    remap = {old: new for new, old in enumerate(order)}  # eski numara -> yeni numara sözlüğü
    labels = np.array([remap[l] for l in labels])  # etiketleri yeni numaralarla değiştir
    return model, labels  # modeli ve düzenlenmiş etiketleri döndür

#BONUS: ÖLÇEKLEMESİZ vs ÖLÇEKLEMELİ KARŞILAŞTIRMA
def run_scaling_comparison(df):
    """Aynı k ile ham, StandardScaler ve log1p+StandardScaler kümelemelerini karşılaştırır."""
    X_raw = df[SPENDING_COLS]  # ham harcama matrisi (Channel ve Region bilerek dışarıda)
    feature_sets = {  # karşılaştırılacak üç veri hazırlama yöntemi
        "Ölçeklemesiz (ham)": X_raw.values,  # hiçbir dönüşüm yok
        "StandardScaler": StandardScaler().fit_transform(X_raw),  # sadece z-skoru: (x - ortalama) / std
        "log1p + StandardScaler": StandardScaler().fit_transform(np.log1p(X_raw)),  # önce log(1+x), sonra z-skoru
    }
    results, profiles, all_labels = [], [], {}  # sonuçları toplayacak boş listeler/sözlük
    for name, X in feature_sets.items():  # her yöntem için döngü
        model, labels = fit_kmeans(X, K_BONUS)  # aynı k ile K-Means çalıştır
        all_labels[name] = labels  # etiketleri sakla (ARI hesabı için)
        sizes = np.bincount(labels, minlength=K_BONUS)  # her kümedeki müşteri sayısı

        results.append({  # bu yöntemin özet satırı
            "yontem": name,  # yöntemin adı
            "k": K_BONUS,  # kullanılan küme sayısı
            "silhouette": round(silhouette_score(X, labels), 4),  # kendi uzayında silhouette skoru
            "inertia": round(model.inertia_, 2),  # küme içi kareler toplamı (ölçekler arası kıyaslanamaz)
            "kume_boyutlari": "/".join(map(str, sizes)),  # örn. "319/75/27/19"
            "en_buyuk_kume_orani_yuzde": round(100 * sizes.max() / len(df), 1),  # en büyük kümenin payı
            "en_kucuk_kume_boyutu": int(sizes.min()),  # en küçük kümenin müşteri sayısı
        })

        # Küme profilini ORİJİNAL birimlerde (m.u.) hesapla: kümeye göre grupla, ortalama al
        prof = df.assign(Cluster=labels).groupby("Cluster")[SPENDING_COLS].mean().round(1)
        prof.insert(0, "musteri_sayisi", sizes)  # küme büyüklüğünü ilk sütunlara ekle
        prof.insert(0, "yontem", name)  # hangi yönteme ait olduğunu ekle
        profiles.append(prof.reset_index())  # Cluster'ı sütuna çevirip listeye ekle

    ham = all_labels["Ölçeklemesiz (ham)"]  # referans olarak ham veri kümelemesi
    for r in results:  # her yöntem için ham kümelemeyle benzerliği hesapla
        r["ari_ham_ile"] = round(adjusted_rand_score(ham, all_labels[r["yontem"]]), 4)  # 1=aynı, 0=rastgele

    sonuc = pd.DataFrame(results)  # sonuç listesini tabloya çevir
    sonuc.to_csv(os.path.join(OUT_DIR, "olcekleme_karsilastirma.csv"), index=False, encoding="utf-8")  # kaydet
    pd.concat(profiles).to_csv(  # üç yöntemin küme ortalamalarını alt alta birleştir
        os.path.join(OUT_DIR, "olcekleme_kume_ortalamalari.csv"), index=False, encoding="utf-8"
    )

    print(f"\n=== ÖLÇEKLEME KARŞILAŞTIRMASI (k={K_BONUS}) ===")  # başlık yazdır
    print(sonuc.to_string(index=False))  # karşılaştırma tablosunu göster
    print("\nNot: Silhouette değerleri farklı uzaylarda hesaplandığı için birebir kıyaslanamaz.")  # uyarı

    plot_comparison(results)  # grafiği çiz


def plot_comparison(results):
    """Üç yöntemin küme boyutlarını yan yana çubuk grafikle gösterir."""
    fig, axes = plt.subplots(1, len(results), figsize=(15, 4.5), sharey=True)  # 3 grafik yan yana, ortak y ekseni
    for ax, r in zip(axes, results):  # her grafik alanı ve her yöntem için
        sizes = list(map(int, r["kume_boyutlari"].split("/")))  # "319/75/27/19" metnini sayı listesine çevir
        bars = ax.bar([f"Küme {i}" for i in range(len(sizes))], sizes, color="#4C72B0")  # çubukları çiz
        ax.bar_label(bars)  # çubukların üstüne müşteri sayısını yaz
        ax.set_title(f"{r['yontem']}\nSilhouette = {r['silhouette']}")  # başlık: yöntem + silhouette
        ax.set_ylabel("Müşteri sayısı")  # y ekseni etiketi
    fig.suptitle(f"Ölçeklemenin küme boyutlarına etkisi (k={K_BONUS})")  # genel başlık
    fig.tight_layout()  # yazıların üst üste binmesini engelle
    fig.savefig(os.path.join(OUT_DIR, "olcekleme_karsilastirma.png"), dpi=150)  # PNG olarak kaydet
    plt.close(fig)  # belleği boşalt

# ANA AKIŞ
if __name__ == "__main__":  # dosya doğrudan çalıştırılırsa burası işler
    data = load_data()  # 1) veriyi oku
    run_eda(data)  # 2) kalite kontrol + özet tablo
    run_scaling_comparison(data)  # 3) bonus karşılaştırma
    print(f"\nTamamlandı. Çıktılar '{OUT_DIR}/' klasörüne yazıldı.")  # bitiş mesajı