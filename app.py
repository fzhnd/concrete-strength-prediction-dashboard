"""Dashboard: python -m streamlit run app.py"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from train import TARGET, evaluate, load_data

st.set_page_config(page_title="Prediksi Kuat Tekan Beton", layout="wide")


@st.cache_resource(show_spinner="Melatih model...")
def build():
    df = load_data()
    return df, evaluate(df)


df, r = build()
features = df.columns.drop(TARGET)
st.title("Prediksi kuat tekan beton")
predict_tab, data_tab, model_tab = st.tabs(["Prediksi", "Analisis data", "Performa model"])

with predict_tab:
    cols = st.columns(4)
    values = {}
    for i, name in enumerate(features):
        unit = "hari" if name == "Age" else "kg/m³"
        lo, hi, mid = float(df[name].min()), float(df[name].max()), float(df[name].median())
        values[name] = cols[i % 4].number_input(f"{name} ({unit})", lo, hi, mid)
    pred = float(r["model"].predict(pd.DataFrame([values])[features])[0])
    st.metric("Perkiraan kuat tekan", f"{pred:.1f} MPa")
    st.info(f"Kesimpulan: beton dengan komposisi ini diperkirakan berkekuatan {pred:.1f} MPa pada "
            f"umur {values['Age']:.0f} hari. Pada validasi, 90% kesalahan prediksi tidak lebih dari "
            f"{r['margin']:.1f} MPa. Hasil ini tetap perlu dibuktikan dengan uji tekan.")
    st.caption("Tiap isian dibatasi pada rentang data, tetapi gabungan nilainya bisa saja "
               "jauh dari campuran yang pernah diuji.")

with data_tab:
    name = st.selectbox("Bahan atau umur", features, index=0)
    st.plotly_chart(px.scatter(df, x=name, y=TARGET, color="Age", title=f"{name} dan kuat tekan"))
    st.plotly_chart(px.histogram(df, x=TARGET, nbins=30, title="Sebaran kuat tekan (MPa)"))
    st.plotly_chart(px.imshow(df.corr().round(2), text_auto=True, height=600, title="Korelasi",
                              color_continuous_scale="RdBu_r", zmin=-1, zmax=1))

with model_tab:
    a, b, c = st.columns(3)
    a.metric("MAE (MPa)", f"{r['scores']['MAE']:.2f}")
    b.metric("RMSE (MPa)", f"{r['scores']['RMSE']:.2f}")
    c.metric("R²", f"{r['scores']['R2']:.3f}")
    fig = px.scatter(x=r["actual"], y=r["pred"], title="Prediksi dan nilai asli (data uji)",
                     labels={"x": "Asli (MPa)", "y": "Prediksi (MPa)"})
    top = float(df[TARGET].max())
    fig.add_shape(type="line", x0=0, y0=0, x1=top, y1=top, line={"dash": "dash"})
    st.plotly_chart(fig)
    imp = r["importance"]
    st.plotly_chart(px.bar(x=imp.values, y=imp.index, orientation="h",
                           title="Pengaruh tiap fitur pada model",
                           labels={"x": "Kenaikan MAE jika fitur diacak (MPa)", "y": "Fitur"}))
    path = Path(__file__).parent / "comparison.csv"
    if path.exists():
        st.subheader("Perbandingan model (validasi silang)")
        st.dataframe(pd.read_csv(path).round(3), hide_index=True)
