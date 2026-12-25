"""Dolandırıcılık tespiti: Streamlit arayüzü."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import fraud_model as fm

st.set_page_config(page_title="İşlem Risk Kontrolü", page_icon="💳", layout="wide")


@st.cache_resource(show_spinner="Veri okunuyor ve model eğitiliyor...")
def hazirla():
    egitim, test = fm.zaman_bol(fm.temizle(fm.veri_yukle()))
    model, ayar = fm.egit(egitim)
    X, y = fm.xy(test)
    return model, ayar, X.reset_index(drop=True), y.to_numpy(), fm.olasilik(model, X)


try:
    model, ayar, X, y, p_test = hazirla()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

st.title("İşlem risk kontrolü")
alarm = p_test >= ayar["inceleme"]
gruplar = {"Yakalanan dolandırıcılık": (y == 1) & alarm, "Kaçırılan dolandırıcılık": (y == 1) & ~alarm,
           "Sahte alarm": (y == 0) & alarm, "Normal işlem": (y == 0) & ~alarm}
with st.sidebar:
    grup = st.selectbox("Test setinden örnek türü", [g for g, m in gruplar.items() if m.any()])
    secenek = np.flatnonzero(gruplar[grup])[:100]
    no = st.selectbox("İşlem", secenek, format_func=lambda i: f"#{i}  (€{X.Amount[i]:.2f})")
    islem = X.loc[[no]].copy()
    st.write("Değerleri değiştirip sonucu izleyin.")
    k = f"{no}_"
    islem["Amount"] = st.number_input("Tutar (€)", 0.0, 30000.0, float(islem.Amount.iloc[0]), key=k + "a")
    saat0 = float(islem.Time.iloc[0] % 86400 / 3600)
    saat = st.slider("Göreli saat", 0.0, 24.0, saat0, key=k + "s")
    islem["Time"] = islem.Time // 86400 * 86400 + saat * 3600
    with st.expander("PCA bileşenleri"):
        for v in ["V4", "V10", "V11", "V12", "V14", "V17"]:
            deger = float(islem[v].iloc[0])
            islem[v] = st.slider(v, min(-30.0, deger), max(15.0, deger), deger, key=k + v)

p = float(fm.olasilik(model, islem)[0])
sonuc = fm.karar(p, ayar["inceleme"], ayar["bloke"])
a, b, c = st.columns(3)
a.metric("Dolandırıcılık olasılığı", f"%{100 * p:.3f}")
b.metric("Karar", sonuc)
c.metric("Seçilen kaydın gerçek etiketi", "Dolandırıcılık" if y[no] else "Normal")
{"Onay": st.success, "İnceleme": st.warning, "Bloke": st.error}[sonuc](
    f"İnceleme eşiği %{100 * ayar['inceleme']:.3f}, bloke eşiği %{100 * ayar['bloke']:.0f}.")

ac = fm.shap_acikla(model, islem)
etki = pd.Series(ac.values[0], index=ac.feature_names)
etki = etki.reindex(etki.abs().sort_values(ascending=False).index).head(8)[::-1]
st.subheader("En etkili faktörler")
st.write("Kırmızı riski artırır, mavi azaltır (SHAP, log-odds). V bileşenleri anonimdir.")
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(etki.index, etki.values, color=["#c4453d" if v > 0 else "#2f5d8a" for v in etki.values])
ax.axvline(0, color="gray", lw=1)
ax.spines[["top", "right"]].set_visible(False)
st.pyplot(fig)
