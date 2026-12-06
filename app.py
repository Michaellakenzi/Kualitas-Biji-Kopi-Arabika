import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Konfigurasi Halaman Web
st.set_page_config(
    page_title="Fuzzy Sugeno - Kualitas Biji Kopi Arabika",
    layout="wide"
)

# ==========================================
# FUNGSI KEANGGOTAAN (TRAPESIUM & SEGITIGA)
# ==========================================
def trapmf(x, a, b, c, d):
    return np.maximum(0, np.minimum(np.minimum((x - a) / (b - a + 1e-9), 1), (d - x) / (d - c + 1e-9)))

def trimf(x, a, b, c):
    return np.maximum(0, np.minimum((x - a) / (b - a + 1e-9), (c - x) / (c - b + 1e-9)))

# ==========================================
# MESIN INFERENSI FUZZY SUGENO ORDE-NOL
# ==========================================
def hitung_fuzzy_sugeno(aroma, acidity):
    # 1. Fuzzifikasi Input Aroma (X1) & Tingkat Keasaman (X2)
    a_low = float(trapmf(aroma, -1, 0, 7.0, 7.5))
    a_med = float(trimf(aroma, 7.25, 7.75, 8.25))
    a_high = float(trapmf(aroma, 8.0, 8.5, 10, 11))

    ac_low = float(trapmf(acidity, -1, 0, 7.0, 7.5))
    ac_med = float(trimf(acidity, 7.25, 7.75, 8.25))
    ac_high = float(trapmf(acidity, 8.0, 8.5, 10, 11))

    # 2. Inferensi 9 Basis Aturan (Operator AND -> min)
    rules = [
        ("R1", "Kurang Harum", "Rendah", min(a_low, ac_low), 75),
        ("R2", "Kurang Harum", "Sedang", min(a_low, ac_med), 75),
        ("R3", "Kurang Harum", "Tinggi", min(a_low, ac_high), 82),
        ("R4", "Cukup Harum", "Rendah", min(a_med, ac_low), 75),
        ("R5", "Cukup Harum", "Sedang", min(a_med, ac_med), 82),
        ("R6", "Cukup Harum", "Tinggi", min(a_med, ac_high), 90),
        ("R7", "Sangat Harum", "Rendah", min(a_high, ac_low), 82),
        ("R8", "Sangat Harum", "Sedang", min(a_high, ac_med), 90),
        ("R9", "Sangat Harum", "Tinggi", min(a_high, ac_high), 90),
    ]

    # 3. Defuzzifikasi Weighted Average
    pembilang = sum(alpha * z for _, _, _, alpha, z in rules)
    penyebut = sum(alpha for _, _, _, alpha, _ in rules)
    skor = pembilang / penyebut if penyebut != 0 else 0.0

    # Klasifikasi Mutu
    if skor >= 85.0:
        kategori = "Sangat Baik (Specialty Grade)"
    elif skor >= 80.0:
        kategori = "Baik (Premium Grade)"
    else:
        kategori = "Standar (Commercial Grade)"

    return skor, kategori, (a_low, a_med, a_high), (ac_low, ac_med, ac_high), rules

# ==========================================
# ANTARMUKA WEB STREAMLIT
# ==========================================
st.title("Sistem Penilaian Kualitas Biji Kopi Arabika (Fuzzy Sugeno)")
st.markdown("Penilaian skor kualitas biji kopi Arabika berdasarkan atribut **Aroma** dan **Tingkat Keasaman (Acidity)** menggunakan metode **Fuzzy Sugeno Orde-Nol**.")

# Sidebar Input
st.sidebar.header("Panel Input Sensorik")
input_aroma = st.sidebar.slider("Skor Aroma (0.00 - 10.00)", 0.0, 10.0, 7.60, 0.05)
input_acidity = st.sidebar.slider("Skor Tingkat Keasaman / Acidity (0.00 - 10.00)", 0.0, 10.0, 8.10, 0.05)

skor_akhir, kategori_mutu, mu_aroma, mu_acidity, daftar_rules = hitung_fuzzy_sugeno(input_aroma, input_acidity)

tab1, tab2 = st.tabs(["Simulasi & Visualisasi Kurva", "Pengujian Dataset CSV (Kaggle)"])

with tab1:
    col1, col2 = st.columns(2)
    col1.metric("Skor Akhir Fuzzy Sugeno", f"{skor_akhir:.2f} / 100")
    col2.metric("Kategori Kualitas Kopi", kategori_mutu)

    st.markdown("---")
    st.subheader("Derajat Keanggotaan (Fuzzifikasi)")
    c1, c2 = st.columns(2)
    with c1:
        st.write(f"**Aroma ({input_aroma:.2f}):**")
        st.write(f"- Kurang Harum: `{mu_aroma[0]:.3f}`")
        st.write(f"- Cukup Harum: `{mu_aroma[1]:.3f}`")
        st.write(f"- Sangat Harum: `{mu_aroma[2]:.3f}`")
    with c2:
        st.write(f"**Tingkat Keasaman ({input_acidity:.2f}):**")
        st.write(f"- Rendah: `{mu_acidity[0]:.3f}`")
        st.write(f"- Sedang: `{mu_acidity[1]:.3f}`")
        st.write(f"- Tinggi: `{mu_acidity[2]:.3f}`")

    st.subheader("Aturan Aktif (α-Predikat > 0)")
    df_aktif = pd.DataFrame([
        {
            "Aturan": kode,
            "Aroma": k_ar,
            "Keasaman": k_ac,
            "α-Predikat": round(alpha, 3),
            "Konstanta (z)": z,
            "α × z": round(alpha * z, 3)
        }
        for kode, k_ar, k_ac, alpha, z in daftar_rules if alpha > 0
    ])
    st.dataframe(df_aktif, use_container_width=True, hide_index=True)

    st.subheader("Grafik Kurva Fungsi Keanggotaan")
    x_val = np.linspace(6.0, 9.5, 500)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))

    ax[0].plot(x_val, trapmf(x_val, -1, 0, 7.0, 7.5), lw=2, label="Kurang Harum")
    ax[0].plot(x_val, trimf(x_val, 7.25, 7.75, 8.25), lw=2, label="Cukup Harum")
    ax[0].plot(x_val, trapmf(x_val, 8.0, 8.5, 10, 11), lw=2, label="Sangat Harum")
    ax[0].axvline(input_aroma, color="red", linestyle="--", lw=1.8, label=f"Input ({input_aroma:.2f})")
    ax[0].set_title("Fungsi Keanggotaan Aroma")
    ax[0].set_xlabel("Skor Aroma")
    ax[0].set_ylabel("Derajat Keanggotaan (μ)")
    ax[0].grid(True, linestyle="--", alpha=0.4)
    ax[0].legend(fontsize=8)

    ax[1].plot(x_val, trapmf(x_val, -1, 0, 7.0, 7.5), lw=2, label="Rendah")
    ax[1].plot(x_val, trimf(x_val, 7.25, 7.75, 8.25), lw=2, label="Sedang")
    ax[1].plot(x_val, trapmf(x_val, 8.0, 8.5, 10, 11), lw=2, label="Tinggi")
    ax[1].axvline(input_acidity, color="red", linestyle="--", lw=1.8, label=f"Input ({input_acidity:.2f})")
    ax[1].set_title("Fungsi Keanggotaan Tingkat Keasaman")
    ax[1].set_xlabel("Skor Keasaman")
    ax[1].set_ylabel("Derajat Keanggotaan (μ)")
    ax[1].grid(True, linestyle="--", alpha=0.4)
    ax[1].legend(fontsize=8)

    plt.tight_layout()
    st.pyplot(fig)

with tab2:
    st.subheader("Pengujian Dataset CQI (`df_arabica_clean.csv`)")
    uploaded_file = st.file_uploader("Unggah file CSV dataset Arabika", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        if "Aroma" in df.columns and "Acidity" in df.columns:
            df_clean = df.dropna(subset=["Aroma", "Acidity"]).copy()
            df_clean = df_clean[(df_clean["Aroma"] > 0) & (df_clean["Acidity"] > 0)]

            n_tampil = st.slider("Jumlah baris yang ditampilkan", 5, len(df_clean), min(25, len(df_clean)))
            df_out = df_clean.head(n_tampil).copy()

            hasil = df_out.apply(lambda r: hitung_fuzzy_sugeno(r["Aroma"], r["Acidity"]), axis=1)
            df_out["Skor_Sugeno"] = [round(h[0], 2) for h in hasil]
            df_out["Kategori_Sugeno"] = [h[1] for h in hasil]

            kolom_pilih = [c for c in ["Country of Origin", "Processing Method", "Aroma", "Acidity", "Total Cup Points", "Skor_Sugeno", "Kategori_Sugeno"] if c in df_out.columns]
            st.dataframe(df_out[kolom_pilih], use_container_width=True, hide_index=True)

            csv_bytes = df_out[kolom_pilih].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Unduh Hasil Pengujian (CSV)",
                data=csv_bytes,
                file_name="hasil_fuzzy_sugeno_arabika.csv",
                mime="text/csv"
            )
        else:
            st.error("File CSV harus memiliki kolom 'Aroma' dan 'Acidity'.")