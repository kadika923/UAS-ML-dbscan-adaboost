from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FOLDER = Path(__file__).parent
cfg = joblib.load(FOLDER / "model_dbscan.joblib")
ada = joblib.load(FOLDER / "model_adaboost.joblib")
FITUR = cfg["fitur"]

st.set_page_config(page_title="UAS Machine Learning", layout="wide")
st.title("UAS Machine Learning")
tab_cluster, tab_klasifikasi = st.tabs(["Clustering (DBSCAN)", "Classification (AdaBoost)"])

# ---------------- Modul Clustering ----------------
with tab_cluster:
    st.info("DBSCAN tidak memprediksi satu data baru. Seluruh data yang dipilih di-cluster ulang (batch).")
    sumber = st.radio("Sumber data", ["Dataset Wholesale bawaan", "Unggah CSV"], horizontal=True)
    if sumber == "Unggah CSV":
        file = st.file_uploader("File CSV data pelanggan", type="csv")
    else:
        file = FOLDER / "Wholesale_customers_data.csv"

    kiri, kanan = st.columns(2)
    eps = kiri.number_input("eps", 0.05, 10.0, cfg["eps"], 0.05)
    min_samples = kanan.number_input("min_samples", 2, 50, cfg["min_samples"])

    if file is not None:
        df = pd.read_csv(file)
        kurang = [f for f in FITUR if f not in df.columns]
        if kurang:
            st.error("Kolom tidak ditemukan: " + ", ".join(kurang))
            data = None
        else:
            data = df[FITUR].apply(pd.to_numeric, errors="coerce")
            if len(data) < 2 or data.isna().any().any() or (data < 0).any().any():
                st.error("Data minimal 2 baris, berupa angka 0 atau lebih, dan tidak boleh kosong.")
                data = None

        if data is not None:
            X = StandardScaler().fit_transform(np.log1p(data))
            df["Cluster"] = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
            isi = df["Cluster"] != -1
            n = df.loc[isi, "Cluster"].nunique()
            if 2 <= n < isi.sum():
                sil = f"{silhouette_score(X[isi], df.loc[isi, 'Cluster']):.3f}"
            else:
                sil = "tidak dapat dihitung"

            a, b, c = st.columns(3)
            a.metric("Jumlah cluster", n)
            b.metric("Jumlah noise", int((~isi).sum()))
            c.metric("Silhouette (tanpa noise)", sil)

            kiri, kanan = st.columns(2)
            with kiri:
                st.subheader("Visualisasi (PCA 2D)")
                titik = PCA(n_components=2).fit_transform(X)
                fig, ax = plt.subplots()
                for label in sorted(df["Cluster"].unique()):
                    m = (df["Cluster"] == label).to_numpy()
                    nama = "Noise" if label == -1 else f"Cluster {label}"
                    ax.scatter(titik[m, 0], titik[m, 1], s=15, label=nama,
                               c="lightgray" if label == -1 else None)
                ax.set_xlabel("PC1")
                ax.set_ylabel("PC2")
                ax.legend()
                st.pyplot(fig)
                plt.close(fig)
            with kanan:
                st.subheader("Karakteristik cluster")
                st.caption("Median pengeluaran per cluster. Label -1 adalah noise.")
                ringkasan = df.groupby("Cluster")[FITUR].median()
                ringkasan.insert(0, "Jumlah", df["Cluster"].value_counts().sort_index())
                st.dataframe(ringkasan)

            st.subheader("Data berlabel cluster")
            st.dataframe(df)
            st.download_button("Unduh hasil (CSV)", df.to_csv(index=False), "hasil_cluster.csv")

# ---------------- Modul Classification ----------------
with tab_klasifikasi:
    st.subheader("Prediksi")
    contoh = [2.0, 5.0, -1.0, -0.5]
    with st.form("prediksi"):
        kolom = st.columns(4)
        nilai = [k.number_input(f, value=v, format="%.5f")
                 for k, f, v in zip(kolom, ada["fitur"], contoh)]
        tekan = st.form_submit_button("Prediksi")
    if tekan:
        x_baru = pd.DataFrame([nilai], columns=ada["fitur"])
        peluang = ada["model"].predict_proba(x_baru)[0]
        kelas = ada["model"].predict(x_baru)[0]
        st.success(f"Hasil prediksi: kelas {kelas}")
        st.write(f"Peluang kelas 0: {peluang[0]:.3f} | Peluang kelas 1: {peluang[1]:.3f}")

    st.subheader("Ringkasan evaluasi model (data uji, split 80:20)")
    cm = ada["confusion_matrix"]
    a, b, c = st.columns(3)
    a.metric("Akurasi", f"{ada['akurasi']:.2%}")
    b.metric("Jumlah data uji", int(cm.sum()))
    c.metric("Salah prediksi", int(cm.sum() - np.trace(cm)))
    kiri, kanan = st.columns(2)
    kiri.write("Confusion matrix")
    kiri.dataframe(pd.DataFrame(cm, index=["Aktual 0", "Aktual 1"], columns=["Prediksi 0", "Prediksi 1"]))
    kanan.write("Precision dan recall")
    kanan.dataframe(pd.DataFrame({"Precision": np.diag(cm) / cm.sum(axis=0),
                                  "Recall": np.diag(cm) / cm.sum(axis=1)},
                                 index=["Kelas 0", "Kelas 1"]).round(4))
