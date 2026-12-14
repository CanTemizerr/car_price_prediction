# CarPrice — İkinci El Araç Fiyat Tahmin Sistemi & FastAPI Değerleme Paneli

<p align="center">
  <a href="#-türkçe"><strong>🇹🇷 Türkçe</strong></a> &nbsp;|&nbsp;
  <a href="#-english"><strong>🇬🇧 English</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-REST%20%26%20Panel-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/XGBoost-R%C2%B2%200.8734-2563EB" alt="XGBoost" />
  <img src="https://img.shields.io/badge/License-MIT-10B981" alt="MIT License" />
</p>

---

## 🇹🇷 Türkçe

### Proje Hakkında

Bu projeyi, ikinci el otomobil ilan verilerinden gerçekçi piyasa değeri tahminleyen bir makine öğrenmesi çalışmasını tek bir Jupyter Notebook denemesinden çıkarıp **üretim (production) standartlarında modüler bir yazılım mimarisine** taşımak amacıyla geliştirdim.

İlk aşamada `notebooks/exploratory_analysis.ipynb` üzerinde yaptığım keşifsel veri analizi (EDA) ve temel modelleme denemelerinin ardından; veri ön işleme, özellik mühendisliği (feature engineering), çapraz doğrulamalı model seçimi ve servis katmanını birbirinden ayırarak **FastAPI** tabanlı bir REST API ve doğrudan tarayıcıdan kullanılabilen etkileşimli bir **Araç Değerleme Paneli** inşa ettim.

### İlk Notebook'tan Modern Mimariye Yaptığım Geliştirmeler

İlk prototipte tespit ettiğim metodolojik ve mimari eksikleri şu adımlarla giderdim:

1. **Veri Sızıntısının (Data Leakage) Giderilmesi:** İlk denemede eksik motor verileri (`horsepower`, `engine_size`, `cylinders`) `train_test_split` öncesinde tüm veri setinin medyanı ile dolduruluyordu. Yeni yapıda geliştirdiğim `CarFeatureBuilder` (`BaseEstimator`, `TransformerMixin`) sayesinde hem marka bazlı hem genel medyan istatistikleri yalnızca eğitim (train) katmanında öğreniliyor.
2. **Gelişmiş Motor Metni (Regex) Ayrıştırma & Elektrikli Araç Ayrımı:** Ham `engine` sütununda `"3.8L V6 24V GDI"` veya `"2.0L I4 Turbo"` gibi ifadelerde `Cylinder` kelimesi geçmediği için silindir sayısının ~%23 oranında `NaN` kalmasına yol açan regex yapısını `V6`, `I4`, `W12`, `Flat 6` kodlarını da yakalayacak şekilde genişlettim. Ayrıca elektrikli araçların içten yanmalı medyan değerleriyle (`3.5L`, `6 silindir`) doldurulması hatasını gidererek elektrikli motorlara özel `is_electric`, `0.0L` hacim ve `0` silindir kuralı tanımladım.
3. **Yeni Alan Özellikleri (Domain Features):** Araç yaşı (`vehicle_age`), yıllık ortalama kullanım (`miles_per_year`), logaritmik kilometre (`log_milage`), litre başına beygir gücü (`hp_per_liter`), turbo/supercharger besleme bayrağı (`is_turbo`) ve şanzıman kademe sayısı (`gear_count`) değişkenlerini ürettim.
4. **Hibrit Kategorik Kodlama & Log-Hedef Dönüşümü:** Düşük kardinaliteli sütunlarda `OneHotEncoder`, yüksek kardinaliteli `marka + model` kombinasyonunda ise aşırı öğrenmeyi (overfitting) önleyen 5-katlı `TargetEncoder` kullandım. Sağdan çarpık fiyat dağılımını dengelemek ve negatif fiyat tahminlerini matematiksel olarak imkansız kılmak için modelleri `TransformedTargetRegressor(log1p / expm1)` ile sardım.
5. **FastAPI Değerleme Paneli:** Türkçe/İngilizce dil geçişi, mil/kilometre birim dönüştürücüsü, seçilen markaya göre modelleri ve tipik motor verilerini otomatik dolduran akıllı form, %80 ampirik piyasa fiyat aralığı ve canlı model karşılaştırma/özellik önem grafikleri içeren modern bir web arayüzü hazırladım.

### Model Performans Karşılaştırması

Aynı `1.5 × IQR` temizleme kriteriyle (3.664 araç, 53 marka) elde ettiğim karşılaştırmalı sonuçlar:

| Model | Test R² | 5-Katlı CV R² | MAE ($) | RMSE ($) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Seçilen Model)** | **0.8734** | **0.8648** | **$4,895** | **$7,594** | **18.27%** |
| HistGradientBoosting | 0.8722 | 0.8588 | $4,862 | $7,627 | 18.19% |
| Random Forest | 0.8458 | 0.8249 | $5,521 | $8,379 | 21.00% |
| Ridge Regression | 0.7563 | 0.7893 | $6,540 | $10,535 | 21.67% |
| *İlk Notebook Referansı (Sızıntılı OHE)* | *0.8668* | *—* | *$5,237* | *$7,789* | *—* |

> Veri sızıntısını tamamen ortadan kaldırmama rağmen yeni özellik mühendisliği ve hedef kodlama yapısı sayesinde ortalama mutlak hatayı (**MAE**) **$5,237** seviyesinden **$4,895** seviyesine düşürdüm.

### Proje Dizin Yapısı

```text
carprice/
├── app/
│   ├── main.py                  # FastAPI uygulaması, REST uç noktaları ve panel sunumu
│   ├── schemas.py               # Pydantic v2 istek/yanıt doğrulama şemaları
│   └── static/                  # Web paneli arayüzü (HTML, CSS, Vanilla JS - TR/EN)
├── src/
│   ├── features.py              # CarFeatureBuilder (regex ayrıştırma ve alan özellikleri)
│   └── train.py                 # Eğitim, 5-katlı CV karşılaştırma ve model dışa aktarma
├── data/
│   └── used_cars.csv            # İkinci el araç veri seti (4.009 kayıt)
├── models/
│   └── metadata.json            # Metrikler, özellik önem skorları ve arayüz kataloğu
├── notebooks/
│   └── exploratory_analysis.ipynb  # İlk EDA ve prototip çalışmalarım
├── tests/
│   └── test_pipeline_and_api.py # Özellik ayrıştırma ve FastAPI uçtan uca testleri
├── pyproject.toml
├── requirements.txt
└── README.md
```

### Kurulum ve Çalıştırma

```bash
# 1. Depoyu klonlayın
git clone https://github.com/CanTemizerr/car_price_prediction.git
cd car_price_prediction

# 2. Sanal ortam oluşturun ve bağımlılıkları kurun
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt

# 3. Modelleri eğitin ve metrik/model dosyalarını üretin
python -m src.train

# 4. FastAPI sunucusunu ve Değerleme Panelini başlatın
uvicorn app.main:app --reload
```

Sunucu ayağa kalktığında:
- **Etkileşimli Değerleme Paneli:** `http://127.0.0.1:8000/`
- **Swagger / OpenAPI Dokümantasyonu:** `http://127.0.0.1:8000/docs`

### Testleri Çalıştırma

```bash
python -m unittest discover -s tests -v
```

### Örnek API Kullanımı

`POST /api/predict`

```bash
curl -X POST "http://127.0.0.1:8000/api/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "brand": "Audi",
    "model": "Q3 45 S line Premium Plus",
    "model_year": 2021,
    "milage": 18500,
    "fuel_type": "Gasoline",
    "transmission": "Automatic",
    "horsepower": 228,
    "engine_size": 2.0,
    "cylinders": 4,
    "is_turbo": true,
    "accident": "None",
    "clean_title": "Yes",
    "ext_col": "White"
  }'
```

---

## 🇬🇧 English

### Overview

I built **CarPrice** to take an exploratory used-car valuation study out of a single Jupyter Notebook and turn it into a **clean, modular, production-ready machine learning service**.

Starting from my initial exploratory analysis in `notebooks/exploratory_analysis.ipynb` on 4,009 used vehicle listings, I redesigned the data pipeline to eliminate train-test leakage, engineered domain-specific automotive features, benchmarked multiple tree and linear ensembles with 5-fold cross-validation, and wrapped the winning pipeline behind a **FastAPI** backend with an interactive bilingual **Valuation Studio** dashboard.

### Key Engineering Improvements

1. **Leak-Free scikit-learn Pipeline:** In the initial notebook prototype, missing engine attributes (`horsepower`, `engine_size`, `cylinders`) were imputed with global medians prior to `train_test_split`. I encapsulated all parsing and imputation inside a custom `CarFeatureBuilder` (`BaseEstimator`, `TransformerMixin`) so brand-level and global fallback medians are fitted strictly on training folds.
2. **High-Recall Engine Regex & EV Powertrain Handling:** Expanded cylinder extraction beyond literal `"Cylinder"` strings to capture `V6`, `I4`, `W12`, `V-10`, and `Flat 6` designations, and explicitly separated electric powertrains (`is_electric`, `0.0L` displacement, `0` cylinders) so EVs are no longer imputed with combustion-engine medians.
3. **Automotive Domain Features:** Added `vehicle_age`, `miles_per_year`, `log_milage`, specific output (`hp_per_liter`), forced-induction detection (`is_turbo`), and normalized transmission types with extracted `gear_count`.
4. **Hybrid Encoding & Log-Price Target:** Paired `OneHotEncoder` for low-cardinality attributes with 5-fold cross-fitted `TargetEncoder` for high-cardinality `brand + model` interactions, wrapped inside `TransformedTargetRegressor(log1p / expm1)` to handle right-skewed vehicle prices cleanly.
5. **Interactive FastAPI Web Panel:** Built a lightweight, zero-framework dashboard served directly by FastAPI featuring `TR`/`EN` language switching, `mi`/`km` odometer conversion, brand-to-model spec auto-fill, empirical 80% market price intervals, and live model benchmark & permutation feature importance views.

### Model Benchmarks

Evaluated on the exact same `1.5 × IQR` filtered vehicle scope (3,664 cars across 53 brands):

| Model | Test R² | 5-Fold CV R² | MAE ($) | RMSE ($) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | **0.8734** | **0.8648** | **$4,895** | **$7,594** | **18.27%** |
| HistGradientBoosting | 0.8722 | 0.8588 | $4,862 | $7,627 | 18.19% |
| Random Forest | 0.8458 | 0.8249 | $5,521 | $8,379 | 21.00% |
| Ridge Regression | 0.7563 | 0.7893 | $6,540 | $10,535 | 21.67% |
| *Initial Notebook Baseline* | *0.8668* | *—* | *$5,237* | *$7,789* | *—* |

### Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/CanTemizerr/car_price_prediction.git
cd car_price_prediction

# 2. Create a virtual environment and install dependencies
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt

# 3. Train candidate models and export artifacts
python -m src.train

# 4. Launch the FastAPI server and Valuation Dashboard
uvicorn app.main:app --reload
```

- **Valuation Dashboard:** `http://127.0.0.1:8000/`
- **Interactive OpenAPI Docs:** `http://127.0.0.1:8000/docs`

### Running Tests

```bash
python -m unittest discover -s tests -v
```

### License

Released under the [MIT License](LICENSE).  
Developed by **Muhammed Can Temizer**.
