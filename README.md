# Kredi Kartı Dolandırıcılık Tespiti: XGBoost ve SHAP

Aşırı dengesiz (%0,17) işlem verisinde şüpheli işlemleri bulur, eşiği maliyete
göre seçer, kararı SHAP ile açıklar ve Streamlit arayüzünde sunar.

## Sonuçlar (zamana göre ayrılmış test: 56.746 işlem, 74 dolandırıcılık)

| Ölçüt | Eşik 0,50 | Maliyet eşiği (≈0,0017) |
|---|---|---|
| Recall | 0,66 | 0,81 |
| Sahte alarm | 1 | 95 |
| Simüle kayıp | 4.191 € | 2.810 € |

PR-AUC 0,808, ROC-AUC 0,986. Kayıp varsayımı: kaçan tutar + 10 €, sahte alarm 3 €.

## Veri

[Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(ULB Machine Learning Group). `creditcard.csv` dosyasını `veri/` klasörüne koyun.
Dosya GitHub'ın 100 MB sınırını aştığı için depoda yoktur.

## Kurulum

Python 3.10+. Windows'ta `baslat.bat` arayüzü, `defteri_ac.bat` defteri açar.

```bash
pip install -r requirements.txt
streamlit run uygulama.py
jupyter notebook fraud_analizi.ipynb
```

## Dosyalar

| Dosya | İçerik |
|---|---|
| `fraud_model.py` | Veri, özellikler, pipeline, CV, eşik, SHAP |
| `fraud_analizi.ipynb` / `.html` | 10 adımlık analiz |
| `uygulama.py` | Web arayüzü |
| `model_ayarlari.json` | Seçilen parametreler ve eşikler |

## Sınırlılıklar

Anonim PCA özellikleri, iki günlük veri, simüle maliyetler; kavram kayması ölçülmedi.
