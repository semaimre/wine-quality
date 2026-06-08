# 🍷 Wine Quality — Random Forest ile Şarap Kalitesi Tahmini

> **BLM0463 Veri Madenciliği — Dönem Projesi**

Bu proje, UCI Machine Learning Repository'den alınan **Wine Quality** veri seti üzerinde **Random Forest** algoritması kullanılarak şarap kalitesinin ikili sınıflandırma (İyi / Kötü) problemi olarak modellenmesini içermektedir.

---

## 📋 İçindekiler

- [Proje Hakkında](#-proje-hakkında)
- [Veri Seti](#-veri-seti)
- [Kullanılan Teknolojiler](#-kullanılan-teknolojiler)
- [Proje Yapısı](#-proje-yapısı)
- [Keşifsel Veri Analizi (EDA)](#-keşifsel-veri-analizi-eda)
- [Model Eğitimi ve Hiperparametre Optimizasyonu](#-model-eğitimi-ve-hiperparametre-optimizasyonu)
- [Sonuçlar](#-sonuçlar)
- [Kurulum ve Çalıştırma](#-kurulum-ve-çalıştırma)
- [Lisans](#-lisans)

---

## 🎯 Proje Hakkında

Bu çalışmada şarabın fizikokimyasal özelliklerinden yola çıkarak kalitesinin tahmin edilmesi amaçlanmıştır. Orijinal veri setindeki kalite skoru (3–9 arası) **ikili sınıflandırma** problemine dönüştürülmüştür:

| Sınıf | Açıklama | Kalite Skoru |
|-------|----------|-------------|
| **0 — Kötü** | Düşük kaliteli şarap | ≤ 6 |
| **1 — İyi** | Yüksek kaliteli şarap | > 6 |

Proje kapsamında **Keşifsel Veri Analizi (EDA)**, **Random Forest modeli**, **GridSearchCV ile hiperparametre optimizasyonu** ve kapsamlı **model değerlendirme** adımları gerçekleştirilmiştir.

---

## 📊 Veri Seti

- **Kaynak:** [UCI Machine Learning Repository — Wine Quality (ID: 186)](https://archive.ics.uci.edu/dataset/186/wine+quality)
- **Toplam Örnek Sayısı:** 6.497 (Kırmızı + Beyaz şarap)
- **Özellik Sayısı:** 11 fizikokimyasal özellik + 1 kalite skoru

### Özellikler

| # | Özellik | Açıklama |
|---|---------|----------|
| 1 | `fixed_acidity` | Sabit asitlik |
| 2 | `volatile_acidity` | Uçucu asitlik |
| 3 | `citric_acid` | Sitrik asit |
| 4 | `residual_sugar` | Kalan şeker |
| 5 | `chlorides` | Klorürler |
| 6 | `free_sulfur_dioxide` | Serbest kükürt dioksit |
| 7 | `total_sulfur_dioxide` | Toplam kükürt dioksit |
| 8 | `density` | Yoğunluk |
| 9 | `pH` | pH değeri |
| 10 | `sulphates` | Sülfatlar |
| 11 | `alcohol` | Alkol oranı |

> **Not:** Veri setinde eksik değer bulunmamaktadır.

---

## 🛠 Kullanılan Teknolojiler

| Teknoloji | Kullanım Amacı |
|-----------|---------------|
| **Python 3.11** | Ana programlama dili |
| **NumPy** | Sayısal hesaplamalar |
| **Pandas** | Veri manipülasyonu |
| **Matplotlib & Seaborn** | Veri görselleştirme |
| **Scikit-learn** | Makine öğrenmesi (Random Forest, GridSearchCV, metrikler) |
| **ucimlrepo** | UCI veri seti indirme |

---

## 📁 Proje Yapısı

```
wine_quality/
├── wine_quality_EDA.ipynb      # Ana Jupyter Notebook (EDA + Model)
├── README.md                   # Bu dosya
├── eda_quality_dist.png        # Kalite dağılımı görseli
├── eda_boxplots.png            # Özellik box-plot görselleri
├── eda_correlation.png         # Korelasyon matrisi görseli
├── feature_importance.png      # Özellik önem sıralaması görseli
├── confusion_matrix.png        # Karmaşıklık matrisi görseli
├── roc_curve.png               # ROC eğrisi görseli
├── oob_error.png               # OOB hata görseli
└── metrics_summary.png         # Metrik özet görseli
```

---

## 🔍 Keşifsel Veri Analizi (EDA)

### Kalite Skoru Dağılımı

Veri setindeki şarapların büyük çoğunluğu **5** ve **6** kalite skoruna sahiptir. Uç değerler (3, 9) oldukça nadirdir ve bu durum **dengesiz sınıf** problemi oluşturmaktadır.

![Kalite Dağılımı](eda_quality_dist.png)

### Özellik Dağılımları (Box Plots)

Her bir fizikokimyasal özelliğin kalite sınıflarına göre dağılımı incelenmiştir. Özellikle **alcohol**, **volatile_acidity** ve **density** özelliklerinde sınıflar arası belirgin farklar gözlemlenmiştir.

![Box Plots](eda_boxplots.png)

### Korelasyon Matrisi

Özellikler arasındaki ilişkileri ortaya koyan korelasyon matrisi aşağıda yer almaktadır. **alcohol** ile kalite arasında pozitif, **density** ile kalite arasında negatif korelasyon dikkat çekmektedir.

![Korelasyon Matrisi](eda_correlation.png)

---

## 🤖 Model Eğitimi ve Hiperparametre Optimizasyonu

### Yöntem: Random Forest Classifier

1. **Veri Ön İşleme:** Kalite skoru ikili sınıfa dönüştürülmüştür (İyi: quality > 6, Kötü: quality ≤ 6)
2. **Eğitim/Test Bölünmesi:** %80 eğitim — %20 test (stratified)
3. **Temel Model:** 100 ağaç ile varsayılan parametrelerle eğitilmiştir
4. **Hiperparametre Optimizasyonu:** `GridSearchCV` ile 5-katlı çapraz doğrulama

### GridSearchCV Parametre Alanı

```python
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'max_features': ['sqrt', 'log2']
}
```

### En İyi Parametreler

| Parametre | Değer |
|-----------|-------|
| `n_estimators` | 200 |
| `max_depth` | 20 |
| `min_samples_split` | 2 |
| `max_features` | sqrt |

---

## 📈 Sonuçlar

### Değerlendirme Metrikleri

Optimize edilmiş modelin test seti üzerindeki performansı:

| Metrik | Değer |
|--------|-------|
| **Accuracy** | 0.8869 |
| **Sensitivity (Recall)** | 0.5625 |
| **Specificity** | 0.9665 |
| **Precision** | 0.8045 |
| **F1-Score** | 0.6621 |
| **ROC-AUC** | 0.9137 |

![Metrik Özeti](metrics_summary.png)

### Karmaşıklık Matrisi (Confusion Matrix)

Model, "Kötü" sınıfını %97 doğrulukla, "İyi" sınıfını ise %56 doğrulukla tahmin etmektedir. Sınıf dengesizliği nedeniyle azınlık sınıfındaki (İyi) recall değeri daha düşüktür.

![Karmaşıklık Matrisi](confusion_matrix.png)

### ROC Eğrisi

Model **0.9137** AUC değeri ile oldukça başarılı bir ayrım performansı sergilemiştir.

![ROC Eğrisi](roc_curve.png)

### Özellik Önem Sıralaması

Random Forest modeline göre şarap kalitesini belirleyen en önemli özellikler:

1. 🥇 **alcohol** — Alkol oranı
2. 🥈 **density** — Yoğunluk
3. 🥉 **chlorides** — Klorürler

![Özellik Önemi](feature_importance.png)

### OOB (Out-of-Bag) Hata Eğrisi

Ağaç sayısının artmasıyla OOB hata oranının nasıl değiştiği aşağıda gösterilmiştir:

![OOB Hata Eğrisi](oob_error.png)

---

## 🚀 Kurulum ve Çalıştırma

### Gereksinimler

```bash
pip install numpy pandas matplotlib seaborn scikit-learn ucimlrepo
```

### Çalıştırma

```bash
# Jupyter Notebook'u başlatın
jupyter notebook wine_quality_EDA.ipynb
```

Notebook içindeki hücreleri sırasıyla çalıştırarak tüm analizi ve model eğitimini tekrarlayabilirsiniz.

---

## 📄 Lisans

Bu proje eğitim amaçlı hazırlanmıştır. Veri seti [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/186/wine+quality) tarafından sağlanmaktadır.

---

<p align="center">
  <i>BLM0463 Veri Madenciliği Dönem Projesi</i>
</p>