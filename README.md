# UAS Machine Learning: DBSCAN dan AdaBoost
Aplikasi online: https://uas-ml-dbscan-adaboost.streamlit.app/

## Dataset dan hasil
| Bagian | Dataset | Hasil |
|---|---|---|
| Clustering (DBSCAN) | [Wholesale Customers](https://archive.ics.uci.edu/dataset/292/wholesale+customers) | 2 cluster, 59 noise, silhouette 0,197 |
| Classification (AdaBoost) | [Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication) | Akurasi uji 99,63% (split 80:20) |

## Isi folder
| File | Keterangan |
|---|---|
| `DBSCAN_Wholesale.ipynb` | EDA, preprocessing, dan clustering |
| `AdaBoost_Banknote.ipynb` | EDA, preprocessing, klasifikasi, dan evaluasi |
| `app.py` | Aplikasi (modul Clustering dan Classification) |
| `model_dbscan.joblib`, `model_adaboost.joblib` | Parameter dan model hasil notebook |
| `*.csv` | Dataset |

## Instalasi
Butuh Python 3.12 atau lebih baru. Jalankan di dalam folder ini:

    pip install -r requirements.txt

Untuk membuka notebook, pasang juga Jupyter: `pip install notebook`

## Menjalankan aplikasi
    python -m streamlit run app.py

Buka alamat yang muncul (biasanya http://localhost:8501).

Jika model gagal dimuat karena versi library berbeda, jalankan ulang kedua notebook (Run All) untuk membuat ulang file `.joblib`.

## Cara pakai
- **Clustering:** pakai dataset bawaan atau unggah CSV berkolom `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicassen`. DBSCAN tidak memprediksi data baru, sehingga seluruh data di-cluster ulang.
- **Classification:** isi empat nilai fitur, lalu klik Prediksi. Ringkasan evaluasi model ada di bawahnya.
