import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.base import BaseEstimator, TransformerMixin
import sklearn.compose._column_transformer as _ct

# Patch kompatibilitas versi scikit-learn saat memuat ColumnTransformer dari Colab
if not hasattr(_ct, '_RemainderColsList'):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList

# Definisi ulang custom transformer agar joblib dapat memuat pipeline tanpa error
class IQROutlierCapper(BaseEstimator, TransformerMixin):
    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X_arr, 25, axis=0)
        q3 = np.nanpercentile(X_arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_bounds_ = q1 - self.factor * iqr
        self.upper_bounds_ = q3 + self.factor * iqr
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float).copy()
        return np.clip(X_arr, self.lower_bounds_, self.upper_bounds_)

st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja - UAS Bengkod UDINUS",
    page_icon="💼",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    model = joblib.load("best_model_pipeline.joblib")
    meta = joblib.load("model_metadata.joblib")
    return model, meta

model, meta = load_artifacts()

st.title("💼 Prediksi Keinginan Pindah Kerja Peserta Pelatihan")
st.markdown(
    f"Aplikasi klasifikasi berbasis Machine Learning menggunakan **{meta['best_model_name']}** "
    f"(*{meta['best_scenario']}*) untuk memprediksi potensi peserta mencari pekerjaan baru."
)

# Ringkasan Performa Model di Sidebar
with st.sidebar:
    st.header("📊 Performa Model Terbaik")
    m = meta["metrics"]
    st.metric("F1-Score", f"{m['F1-Score']:.2%}")
    st.metric("Accuracy", f"{m['Accuracy']:.2%}")
    st.metric("Precision", f"{m['Precision']:.2%}")
    st.metric("Recall", f"{m['Recall']:.2%}")
    st.caption("UAS Bengkel Koding Data Science - UDINUS")

# Form Input Fitur Peserta
st.subheader("📝 Masukkan Data Profil & Aktivitas Peserta")
with st.form("form_prediksi"):
    user_input = {}
    cols = st.columns(3)

    # Render input numerik
    for idx, col_name in enumerate(meta["num_features"]):
        with cols[idx % 3]:
            label_clean = col_name.replace("_", " ").title()
            default_val = meta["num_defaults"].get(col_name, 0.0)
            if col_name == "indeks_pembangunan_kota":
                user_input[col_name] = st.slider(label_clean, 0.0, 1.0, float(np.clip(default_val, 0.0, 1.0)), 0.01)
            else:
                user_input[col_name] = st.number_input(label_clean, min_value=0.0, value=float(default_val))

    # Render input kategorikal
    offset = len(meta["num_features"])
    for idx, col_name in enumerate(meta["cat_features"]):
        with cols[(offset + idx) % 3]:
            label_clean = col_name.replace("_", " ").title()
            options = meta["cat_options"].get(col_name, ["tidak diketahui"])
            user_input[col_name] = st.selectbox(label_clean, options=options)

    submitted = st.form_submit_button("🔍 Prediksi Sekarang", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([user_input])[meta["feature_order"]]
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0] if hasattr(model, "predict_proba") else None

    st.divider()
    st.subheader("🎯 Hasil Prediksi")
    if pred == 1:
        st.error("**Hasil: Peserta Berpotensi INGIN PINDAH KERJA (1)**")
        st.write("Rekomendasi: Lakukan evaluasi retensi atau penawaran jalur karier sebelum penempatan akhir.")
    else:
        st.success("**Hasil: Peserta Cenderung BERTAHAN / TIDAK PINDAH KERJA (0)**")
        st.write("Rekomendasi: Peserta memiliki komitmen tinggi untuk direkrut setelah lulus pelatihan.")

    if proba is not None:
        prob_df = pd.DataFrame({
            "Kategori": ["Tidak Pindah Kerja (0)", "Ingin Pindah Kerja (1)"],
            "Probabilitas": [proba[0], proba[1]]
        })
        st.bar_chart(prob_df.set_index("Kategori"))