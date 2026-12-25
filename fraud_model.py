"""Kredi kartı dolandırıcılık tespiti: veri, pipeline, CV, eşik ve açıklama."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

VERI_YOLU = "veri/creditcard.csv"
TOHUM = 42
INCELEME_MALIYETI = 3.0    # € / sahte alarm (varsayım)
SABIT_CEZA = 10.0          # € / kaçan dolandırıcılık, tutara ek (varsayım)
BLOKE_ESIGI = 0.5          # otomatik bloke yalnızca yüksek güvende


def veri_yukle(yol=VERI_YOLU):
    if not Path(yol).exists():
        raise FileNotFoundError(f"{yol} yok. İndirme bağlantısı README.md dosyasında.")
    return pd.read_csv(yol)


def temizle(df):
    """Birebir yinelenen satırları siler, zamana göre sıralar."""
    return df.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)


def zaman_bol(df, test_orani=0.2):
    """Son dönem test olur; aynı saniyedeki işlemler iki kümeye bölünmez."""
    sinir = df["Time"].quantile(1 - test_orani)
    return df[df["Time"] < sinir], df[df["Time"] >= sinir]


def xy(df):
    return df.drop(columns="Class"), df["Class"]


class OzellikUretici(TransformerMixin, BaseEstimator):
    """Durumsuz: döngüsel saat ve log tutar."""

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        d = X.drop(columns=["Time", "Amount"])
        # Time ilk işlemden itibaren saniyedir; "saat" gerçek saat değil, göreli saattir
        aci = 2 * np.pi * (X["Time"] % 86400) / 86400
        d["saat_sin"], d["saat_cos"] = np.sin(aci), np.cos(aci)
        d["log_tutar"] = np.log1p(X["Amount"])
        return d


def pipeline_kur(model, smote=False):
    olcek = ColumnTransformer([("tutar", RobustScaler(), ["log_tutar"])],
                              remainder="passthrough", verbose_feature_names_out=False).set_output(transform="pandas")
    adimlar = [("ozellik", OzellikUretici()), ("olcek", olcek)]
    if smote:   # imblearn yalnızca fit sırasında örnekler; doğrulama verisine dokunmaz
        adimlar.append(("smote", SMOTE(sampling_strategy=0.1, random_state=TOHUM)))
    return Pipeline(adimlar + [("model", model)])


def xgb_kur(**p):
    return XGBClassifier(**({"tree_method": "hist", "eval_metric": "aucpr",
                             "random_state": TOHUM, "n_jobs": -1} | p))


def onbellekli(anahtar, fonksiyon, klasor="onbellek"):
    """Sonucu diske yazar. Kodu değiştirirseniz klasörü silin."""
    yol = Path(klasor) / f"{anahtar}.joblib"
    if yol.exists():
        return joblib.load(yol)
    sonuc = fonksiyon()
    yol.parent.mkdir(exist_ok=True)
    joblib.dump(sonuc, yol)
    return sonuc


def cv_tahmin(model, X, y):
    """5 katlı CV: (kat dışı olasılıklar, [doğrulama indeksleri])."""
    oof, katlar = np.zeros(len(y)), []
    imza = joblib.hash((repr(model.steps), len(y)))
    for i, (eg, dg) in enumerate(StratifiedKFold(5, shuffle=True, random_state=TOHUM).split(X, y)):
        oof[dg] = onbellekli(f"{imza}_{i}", lambda: clone(model).fit(
            X.iloc[eg], y.iloc[eg]).predict_proba(X.iloc[dg])[:, 1])
        katlar.append(dg)
    return oof, katlar


def duzelt(p, agirlik):
    """scale_pos_weight ile şişen skoru olasılık ölçeğine yaklaştırır (sıralama değişmez)."""
    return p / (p + agirlik * (1 - p))


def olasilik(model, X):
    return duzelt(model.predict_proba(X)[:, 1], model[-1].get_params()["scale_pos_weight"] or 1)


def maliyet(y, p, tutar, esik):
    """Toplam kayıp (€): kaçan işlem tutarı + ceza + sahte alarm incelemeleri."""
    y, p, tutar = np.asarray(y), np.asarray(p), np.asarray(tutar)
    alarm = p >= esik
    kacan = (y == 1) & ~alarm
    return float(tutar[kacan].sum() + SABIT_CEZA * kacan.sum()
                 + INCELEME_MALIYETI * ((y == 0) & alarm).sum())


def esik_bul(y, p, tutar, izgara=None):
    izgara = np.logspace(-6, np.log10(0.99), 300) if izgara is None else izgara
    kayip = [maliyet(y, p, tutar, t) for t in izgara]
    return float(izgara[int(np.argmin(kayip))])


def karar(p, inceleme, bloke):
    return "Bloke" if p >= bloke else ("İnceleme" if p >= inceleme else "Onay")


def egit(egitim, ayar_yolu="model_ayarlari.json"):
    a = json.loads(Path(ayar_yolu).read_text(encoding="utf-8"))
    return pipeline_kur(xgb_kur(**a["parametreler"])).fit(*xy(egitim)), a


def shap_acikla(model, X):
    import shap
    Z = model[:-1].transform(X)
    ac = shap.TreeExplainer(model["model"])(Z)
    # Ağırlık düzeltmesi log-odds uzayında sabit kaymadır
    ac.base_values = ac.base_values - np.log(model["model"].get_params()["scale_pos_weight"] or 1)
    return ac
