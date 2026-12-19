"""
Müşteri Segmentasyonu - UCI Wholesale Customers
COMMIT 2: Keşifsel veri analizi (EDA) + ölçeklemesiz / ölçeklemeli K-Means karşılaştırması

Çalıştırma : python musteri_segmentasyonu.py
Çıktılar   : outputs/ klasörü
"""
#KÜTÜPHANELER VE SABİTLER
import os  # klasör ve dosya işlemleri için
import json  # metrikleri JSON dosyasına yazmak için

import matplotlib  # grafik kütüphanesinin ana paketi

matplotlib.use("Agg")  # ekran açmadan grafiği doğrudan PNG dosyasına çizer
import matplotlib.pyplot as plt  # grafik çizme arayüzü
import numpy as np  # sayısal işlemler (log dönüşümü, diziler)
import pandas as pd  # tablo (DataFrame) işlemleri
from sklearn.cluster import KMeans  # K-Means kümeleme algoritması
from sklearn.decomposition import PCA  # 6 boyutu 2 boyuta indirmek için
from sklearn.metrics import adjusted_rand_score  # iki kümelemenin benzerlik ölçüsü
from sklearn.metrics import silhouette_score  # küme kalitesi ölçüsü (-1 ile 1 arası)
from sklearn.preprocessing import StandardScaler  # z-skoru ölçekleme

RANDOM_STATE = 42  # rastgelelik sabit kalsın, her çalıştırmada aynı sonuç çıksın
K_OPT = 3  # SEÇİLEN KÜME SAYISI -> elbow/silhouette grafiğine bakıp kendin karar ver
K_MIN, K_MAX = 2, 10  # taranacak küme sayısı aralığı (K_MAX dahil)
KUME_ADLARI_MANUEL = {
    0: "Taze ve donmuş ağırlıklı Horeca",
    1: "Yüksek hacimli geniş sepet",
    2: "Bakkaliye ve temizlik odaklı,düşük taze harcamalı",
}  # kendi isimlerin için: {0: "Toptancı", 1: "Küçük market"} gibi doldur
ONERI_MANUEL = {
    0: "Günlük teslimat ve taze/donmuş ürün kampanyaları sun; süt ve bakkaliye için çapraz satış öner.",
    1: "Toplu alım indirimi ve sadakat sözleşmesi ile büyük sepetli müşterileri elde tut.",
    2: "Bakkaliye ve temizlik/kağıt ürünlerini paket halinde, koli bazlı fiyatla sat.",
}

KATEGORI_TR = {  # sütun adı -> Türkçe ad
    "Fresh": "Taze ürün", "Milk": "Süt ürünleri", "Grocery": "Bakkaliye",
    "Frozen": "Donmuş ürün", "Detergents_Paper": "Deterjan/kağıt", "Delicassen": "Şarküteri",
}

ONERI = {  # baskın harcama kalemine göre pazarlama önerisi (taslak, kendin düzenleyebilirsin)
    "Fresh": "Günlük/sık teslimat ve taze ürün kampanyaları sun.",
    "Milk": "Süt ürünlerinde toplu alım indirimi ve soğuk zincir garantisi sun.",
    "Grocery": "Bakkaliye ürünlerinde koli bazlı fiyat ve abonelik sipariş sistemi sun.",
    "Frozen": "Donmuş ürünlerde mevsimsel kampanya ve ücretsiz dondurucu tedariki sun.",
    "Detergents_Paper": "Temizlik/kağıt ürünlerini paket (bundle) halinde sat.",
    "Delicassen": "Şarküteri ürünlerinde deneme paketleri ve özel ürün tanıtımı yap.",
}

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

def build_scaled_features(df):
    """Ana model için log1p + StandardScaler uygulanmış matrisi üretir."""
    X_raw = df[SPENDING_COLS]  # ham harcama matrisi
    X_log = np.log1p(X_raw)  # log(1+x): sağa çarpıklığı azaltır, 0 değerinde de çalışır
    return StandardScaler().fit_transform(X_log)  # her sütunu ort=0, std=1 yap

# K-MEANS YARDIMCI FONKSİYONU
def fit_kmeans(X, k, seed=RANDOM_STATE):
    """K-Means eğitir; kümeleri büyükten küçüğe yeniden numaralandırır."""
    model = KMeans(
        n_clusters=k,  # kaç küme çıkarılacak
        init="k-means++",  # başlangıç merkezlerini birbirinden uzak seç (akıllı başlangıç)
        n_init=10,  # 10 farklı başlangıç dene, en düşük inertia'lı olanı al
        random_state=seed,  # sonuç tekrarlanabilir olsun
    )
    labels = model.fit_predict(X)  # modeli eğit ve her müşteriye küme numarası ata
    order = pd.Series(labels).value_counts().index.to_numpy()  # kümeleri büyükten küçüğe sırala
    remap = {old: new for new, old in enumerate(order)}  # eski numara -> yeni numara sözlüğü
    labels = np.array([remap[l] for l in labels])  # etiketleri yeni numaralarla değiştir
    centers = model.cluster_centers_[order]  # merkezleri de aynı sıraya diz
    return model, labels, centers  # modeli ve düzenlenmiş etiketleri döndür

def select_k(X_scaled):
    """k=2..10 için inertia ve silhouette hesaplar, tabloyu ve grafiği kaydeder."""
    rows = []  # her k için sonuç satırı burada toplanacak
    for k in range(K_MIN, K_MAX + 1):  # k = 2, 3, ..., 10
        model, labels, _ = fit_kmeans(X_scaled, k)  # modeli eğit
        rows.append({
            "k": k,  # küme sayısı
            "inertia": model.inertia_,  # küme içi kareler toplamı (WCSS), küçük = sıkı kümeler
            "silhouette": silhouette_score(X_scaled, labels),  # -1..1, büyük = ayrık kümeler
        })
    metrics = pd.DataFrame(rows).round(4)  # listeyi tabloya çevir
    metrics.to_csv(os.path.join(OUT_DIR, "k_secim_metrikleri.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))  # yan yana iki grafik
    axes[0].plot(metrics["k"], metrics["inertia"], marker="o")  # Elbow eğrisi
    axes[0].set_title("Elbow Yöntemi (Inertia)")  # başlık
    axes[0].set_xlabel("Küme sayısı (k)")  # x ekseni
    axes[0].set_ylabel("Inertia (WCSS)")  # y ekseni
    axes[1].plot(metrics["k"], metrics["silhouette"], marker="o", color="darkgreen")
    axes[1].set_title("Silhouette Skoru")  # başlık
    axes[1].set_xlabel("Küme sayısı (k)")  # x ekseni
    axes[1].set_ylabel("Silhouette")  # y ekseni
    for ax in axes:  # iki grafiğe de seçilen k'yi gösteren dikey çizgi çiz
        ax.axvline(K_OPT, color="red", linestyle="--", label=f"Seçilen k = {K_OPT}")
        ax.legend()  # etiketleri göster
    fig.tight_layout()  # yazılar üst üste binmesin
    fig.savefig(os.path.join(OUT_DIR, "elbow_silhouette.png"), dpi=150)  # PNG olarak kaydet
    plt.close(fig)  # belleği boşalt

    # k=2 genelde en yüksek silhouette'i verir ama çoğunlukla sadece Channel ayrımını bulur.
    # Bu yüzden k>=3 içindeki en iyi skoru ipucu olarak yazdırıyoruz.
    best = metrics[metrics["k"] >= 3].sort_values("silhouette", ascending=False).iloc[0]
    print("\n=== K SEÇİMİ ===")
    print(metrics.to_string(index=False))
    print(f"İpucu: k>=3 içinde en yüksek silhouette k={int(best['k'])} "
          f"({best['silhouette']}). Seçilen K_OPT = {K_OPT}")
    return metrics


def check_stability(X_scaled):
    """Farklı rastgele başlangıçlarla etiketlerin ne kadar tutarlı olduğunu ölçer (ARI)."""
    _, ref_labels, _ = fit_kmeans(X_scaled, K_OPT, seed=RANDOM_STATE)  # referans kümeleme
    aris = []  # her tohum için ARI değerleri
    for seed in [0, 1, 2, 3, 4]:  # 5 farklı rastgele başlangıç
        _, lab, _ = fit_kmeans(X_scaled, K_OPT, seed=seed)  # o tohumla kümele
        aris.append(adjusted_rand_score(ref_labels, lab))  # 1 = birebir aynı gruplama
    print(f"Kararlılık (ARI) ortalama={np.mean(aris):.3f}, en düşük={np.min(aris):.3f}")
    return float(np.mean(aris)), float(np.min(aris))


def final_model_and_pca(df, X_scaled):
    """Nihai K-Means'i eğitir, kümeleri df'e ekler ve PCA grafiğini çizer."""
    model, labels, centers = fit_kmeans(X_scaled, K_OPT)  # nihai model
    df["Cluster"] = labels  # her müşterinin küme numarasını tabloya ekle
    sil = silhouette_score(X_scaled, labels)  # nihai silhouette

    pca = PCA(n_components=2, random_state=RANDOM_STATE)  # 6 boyut -> 2 boyut
    coords = pca.fit_transform(X_scaled)  # müşterilerin 2B koordinatları
    center_coords = pca.transform(centers)  # küme merkezlerinin 2B koordinatları
    var_ratio = pca.explained_variance_ratio_  # her bileşenin açıkladığı varyans oranı

    fig, ax = plt.subplots(figsize=(8, 6))  # tek grafik
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=18, alpha=0.7)
    ax.scatter(center_coords[:, 0], center_coords[:, 1], c="black", marker="X", s=200,
               label="Küme merkezi")  # merkezleri büyük X ile göster
    ax.set_xlabel(f"PC1 (%{var_ratio[0] * 100:.1f} varyans)")  # x ekseni + açıklanan varyans
    ax.set_ylabel(f"PC2 (%{var_ratio[1] * 100:.1f} varyans)")  # y ekseni + açıklanan varyans
    ax.set_title(f"K-Means Kümeleri (k={K_OPT}) - PCA 2B Görünüm")  # başlık
    ax.legend(*scatter.legend_elements(), title="Küme", loc="upper right")  # küme renk açıklaması
    ax.add_artist(ax.legend(handles=[plt.Line2D([], [], marker="X", color="black",
                                                linestyle="", label="Küme merkezi")],
                            loc="lower right"))  # merkez işareti için ikinci açıklama
    fig.tight_layout()  # yerleşimi düzelt
    fig.savefig(os.path.join(OUT_DIR, "kume_pca_grafigi.png"), dpi=150)  # kaydet
    plt.close(fig)  # belleği boşalt

    return model, sil, var_ratio

def build_segment_profile(df):
    """Her kümenin ortalama harcamasını orijinal birimlerde (m.u.) hesaplar ve kaydeder."""
    sayilar = df["Cluster"].value_counts().sort_index()  # kümelerin müşteri sayıları
    profil = df.groupby("Cluster")[SPENDING_COLS].mean().round(0)  # küme başına ortalama harcama
    profil.insert(0, "Musteri_Sayisi", sayilar)  # müşteri sayısı sütunu
    profil.insert(1, "Oran_Yuzde", (sayilar / len(df) * 100).round(1))  # veri içindeki payı
    profil["Perakende_Orani_Yuzde"] = (  # kümedeki Perakende (Channel=2) müşteri oranı
        df.groupby("Cluster")["Channel"].apply(lambda s: (s == 2).mean() * 100).round(1)
    )
    profil.to_csv(os.path.join(OUT_DIR, "segment_profil_tablosu.csv"))  # CSV olarak kaydet
    return profil


def channel_crosstab(df):
    """Kümeler ile Channel (Horeca/Perakende) arasındaki örtüşmeyi gösterir (doğrulama)."""
    kanal = df["Channel"].map({1: "Horeca", 2: "Perakende"})  # sayıları isme çevir
    tablo = pd.crosstab(df["Cluster"], kanal)  # satır: küme, sütun: kanal
    tablo.to_csv(os.path.join(OUT_DIR, "kume_channel_capraz_tablo.csv"))  # kaydet
    print("\n=== KÜME x CHANNEL ÇAPRAZ TABLOSU ===")
    print(tablo.to_string())
    return tablo


def name_clusters(df, profil):
    """Küme adı ve pazarlama önerisi üretir (taslak; KUME_ADLARI_MANUEL ile ezilebilir)."""
    genel = df[SPENDING_COLS].mean()  # tüm müşterilerin ortalama harcaması
    oran = profil[SPENDING_COLS] / genel  # küme ortalaması / genel ortalama (1'den büyük = ortalamanın üstü)
    adlar, oneriler = {}, {}  # küme -> ad, küme -> öneri
    for c in profil.index:  # her küme için
        sirali = oran.loc[c].sort_values(ascending=False)  # en yüksek orandan en düşüğe
        guclu = [k for k in sirali.index[:2] if sirali[k] > 1.2]  # ortalamanın %20+ üstündeki ilk 2 kalem
        if guclu:  # belirgin bir baskın kalem varsa
            ad = " + ".join(KATEGORI_TR[k] for k in guclu) + " ağırlıklı"  # örn. "Taze ürün ağırlıklı"
            oneri = ONERI[guclu[0]]  # en baskın kalemin önerisi
        else:  # hiçbir kalem belirgin değilse
            ad = "Dengeli / düşük harcama"  # genel ad
            oneri = "Genel kampanyalar ve ilk sipariş indirimi ile sipariş sıklığını artır."
        ad = KUME_ADLARI_MANUEL.get(c, ad)  # elle yazdığın ad varsa onu kullan
        oneri = ONERI_MANUEL.get(c, oneri)  # elle yazdığın öneri varsa onu kullan
        adlar[c] = f"Küme {c} - {ad}"  # numarayı başa ekle (aynı ad çıksa bile karışmaz)
        oneriler[c] = oneri
    return adlar, oneriler


def write_report_and_metrics(df, profil, adlar, oneriler, stab, sil, var_ratio):
    """oneri_raporu.md ve metrikler.json dosyalarını yazar."""
    satirlar = [f"# Müşteri Segmentasyonu Öneri Raporu (k={K_OPT})", ""]  # başlık
    for c in profil.index:  # her küme için bir bölüm
        satirlar += [
            f"## {adlar[c]}",
            f"- Müşteri sayısı: {int(profil.loc[c, 'Musteri_Sayisi'])} (%{profil.loc[c, 'Oran_Yuzde']})",
            f"- Perakende oranı: %{profil.loc[c, 'Perakende_Orani_Yuzde']}",
            "- Ortalama harcama (m.u.): " + ", ".join(
                f"{KATEGORI_TR[k]}={int(profil.loc[c, k])}" for k in SPENDING_COLS),
            f"- Öneri: {oneriler[c]}",
            "",
        ]
    with open(os.path.join(OUT_DIR, "oneri_raporu.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar))  # markdown dosyasını yaz

    metrikler = {  # rapora yazacağın temel sayılar
        "k": K_OPT,
        "silhouette": round(float(sil), 4),
        "ari_ortalama": round(stab[0], 4),
        "ari_en_dusuk": round(stab[1], 4),
        "pca_varyans_pc1": round(float(var_ratio[0]), 4),
        "pca_varyans_pc2": round(float(var_ratio[1]), 4),
        "kume_boyutlari": {int(c): int(profil.loc[c, "Musteri_Sayisi"]) for c in profil.index},
    }
    with open(os.path.join(OUT_DIR, "metrikler.json"), "w", encoding="utf-8") as f:
        json.dump(metrikler, f, ensure_ascii=False, indent=2)  # JSON olarak kaydet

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
        model, labels, _ = fit_kmeans(X, K_OPT)  # aynı k ile K-Means çalıştır
        all_labels[name] = labels  # etiketleri sakla (ARI hesabı için)
        sizes = np.bincount(labels, minlength=K_OPT)  # her kümedeki müşteri sayısı

        results.append({  # bu yöntemin özet satırı
            "yontem": name,  # yöntemin adı
            "k": K_OPT,  # kullanılan küme sayısı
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

    print(f"\n=== ÖLÇEKLEME KARŞILAŞTIRMASI (k={K_OPT}) ===")  # başlık yazdır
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
    fig.suptitle(f"Ölçeklemenin küme boyutlarına etkisi (k={K_OPT})")  # genel başlık
    fig.tight_layout()  # yazıların üst üste binmesini engelle
    fig.savefig(os.path.join(OUT_DIR, "olcekleme_karsilastirma.png"), dpi=150)  # PNG olarak kaydet
    plt.close(fig)  # belleği boşalt

# ANA AKIŞ
if __name__ == "__main__":  # dosya doğrudan çalıştırılırsa burası işler
    data = load_data()  # 1) veriyi oku
    run_eda(data)  # 2) kalite kontrol + özet tablo
    X_scaled = build_scaled_features(data)  # 3) log1p + StandardScaler uygula
    select_k(X_scaled)  # 4) k=2..10 için elbow + silhouette taraması
    stab = check_stability(X_scaled)  # 5) farklı tohumlarla kararlılık (ARI) kontrolü
    _, sil, var_ratio = final_model_and_pca(data, X_scaled)  # 6) nihai model + PCA grafiği
    profil = build_segment_profile(data)  # 7) orijinal birimlerde segment profili
    channel_crosstab(data)  # 8) küme x Channel doğrulama tablosu
    adlar, oneriler = name_clusters(data, profil)  # 9) küme adları ve öneriler
    write_report_and_metrics(data, profil, adlar, oneriler, stab, sil, var_ratio)  # 10) rapor + JSON
    run_scaling_comparison(data)  # 11) bonus karşılaştırma
    print("\n=== SEGMENT PROFİLİ (m.u.) ===")
    print(profil.to_string())
    print(f"\nTamamlandı. Çıktılar '{OUT_DIR}/' klasörüne yazıldı.")  # bitiş mesajı