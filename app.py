import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

# Konfigurasi Halaman (wajib di paling atas)
st.set_page_config(
    page_title="Gas Turbine Emission Prediction - Kelompok 04",
    page_icon="⚡",
    layout="wide"
)

# --- FUNGSI FUZZY INFERENCE (MAMDANI) ---
def trapmf(x, a, b, c, d):
    return np.maximum(0, np.minimum(np.minimum((x - a) / (b - a + 1e-9), 1.0), (d - x) / (d - c + 1e-9)))

def trimf(x, a, b, c):
    return np.maximum(0, np.minimum((x - a) / (b - a + 1e-9), (c - x) / (c - b + 1e-9)))

def fuzzy_emission_decision(co_val, nox_val):
    x_risk = np.linspace(0, 100, 300)
    risk_aman    = trapmf(x_risk, 0, 0, 25, 45)
    risk_waspada = trimf(x_risk, 35, 55, 75)
    risk_bahaya  = trapmf(x_risk, 65, 80, 100, 100)

    co  = np.clip(co_val, 0, 15)
    nox = np.clip(nox_val, 30, 120)

    mu_co = {
        'Rendah': float(trapmf(co, 0, 0, 1.5, 3.5)),
        'Sedang': float(trimf(co, 2.0, 4.5, 7.5)),
        'Tinggi': float(trapmf(co, 6.0, 8.5, 15, 15))
    }
    mu_nox = {
        'Rendah': float(trapmf(nox, 30, 30, 55, 70)),
        'Sedang': float(trimf(nox, 60, 75, 90)),
        'Tinggi': float(trapmf(nox, 80, 95, 120, 120))
    }

    alpha_aman = max(
        min(mu_co['Rendah'], mu_nox['Rendah']),
        min(mu_co['Rendah'], mu_nox['Sedang']),
        min(mu_co['Sedang'], mu_nox['Rendah'])
    )
    alpha_waspada = max(
        min(mu_co['Rendah'], mu_nox['Tinggi']),
        min(mu_co['Sedang'], mu_nox['Sedang']),
        min(mu_co['Tinggi'], mu_nox['Rendah'])
    )
    alpha_bahaya = max(
        min(mu_co['Sedang'], mu_nox['Tinggi']),
        min(mu_co['Tinggi'], mu_nox['Sedang']),
        min(mu_co['Tinggi'], mu_nox['Tinggi'])
    )

    agg = np.fmax(
        np.fmin(alpha_aman, risk_aman),
        np.fmax(np.fmin(alpha_waspada, risk_waspada), np.fmin(alpha_bahaya, risk_bahaya))
    )
    skor = float(np.sum(x_risk * agg) / (np.sum(agg) + 1e-9))

    if skor < 40:
        return round(skor, 2), "AMAN (Normal)", "Operasi turbin optimal. Pertahankan parameter saat ini."
    elif skor < 70:
        return round(skor, 2), "WASPADA (Perlu Tuning)", "Emisi meningkat. Periksa rasio udara-bahan bakar & suhu TIT."
    else:
        return round(skor, 2), "BAHAYA (Kritis)", "Emisi melampaui batas aman! Lakukan koreksi beban & inspeksi segera."

@st.cache_resource
def load_inference_artifacts():
    models = {
        "PSO + NN (9 Fitur)": tf.keras.models.load_model("W14_PSO_TUNING_KEL/pso_nn_model.h5", compile=False),
        "GA + PSO + NN (7 Fitur)": tf.keras.models.load_model("W14_PSO_TUNING_KEL/ga_pso_nn_model.h5", compile=False),
    }
    if os.path.exists("W15_FUZZY_INTEGRATION_KEL4/baseline_nn_model.h5"):
        models["Baseline NN (9 Fitur)"] = tf.keras.models.load_model("W15_FUZZY_INTEGRATION_KEL4/baseline_nn_model.h5", compile=False)
    if os.path.exists("W15_FUZZY_INTEGRATION_KEL4/ga_nn_model.h5"):
        models["GA + NN (7 Fitur)"] = tf.keras.models.load_model("W15_FUZZY_INTEGRATION_KEL4/ga_nn_model.h5", compile=False)

    sc_all = joblib.load("W15_FUZZY_INTEGRATION_KEL4/scaler_X_all.pkl")
    sc_ga  = joblib.load("W15_FUZZY_INTEGRATION_KEL4/scaler_X_ga (2).pkl")
    sc_y   = joblib.load("W15_FUZZY_INTEGRATION_KEL4/scaler_y (1).pkl")
    return models, sc_all, sc_ga, sc_y

# --- CUSTOM CSS (TEMA DARK EMERALD / TRADEVISION) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Latar belakang utama gelap pekat */
    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"] {
        background-color: #070E15 !important;
        color: #E2E8F0 !important;
    }

    /* Kontainer utama */
    .main .block-container,
    [data-testid="stMainBlockContainer"] {
        background-color: #070E15;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Teks umum & Judul terang agar 100% terbaca */
    h1, h2, h3, h4 {
        color: #F8FAFC !important;
        font-weight: 700 !important;
    }
    p, li, span, label {
        color: #CBD5E1;
    }

    /* Sidebar gelap dengan border tipis */
    [data-testid="stSidebar"] {
        background-color: #0B141E !important;
        border-right: 1px solid rgba(0, 229, 176, 0.14);
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span {
        color: #94A3B8 !important;
    }

    /* Hilangkan bulatan default radio button di sidebar */
    [data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
        display: none;
    }

    /* Item menu sidebar */
    [data-testid="stSidebar"] div[role="radiogroup"] label {
        padding: 10px 16px;
        border-radius: 12px;
        margin-bottom: 6px;
        border: 1px solid transparent;
        transition: all 0.2s ease;
        cursor: pointer;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background-color: rgba(0, 229, 176, 0.08);
        border: 1px solid rgba(0, 229, 176, 0.2);
    }

    /* Menu aktif bergaya neon emerald */
    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background-color: rgba(0, 229, 176, 0.14) !important;
        border: 1px solid rgba(0, 229, 176, 0.45) !important;
        box-shadow: 0 0 12px rgba(0, 229, 176, 0.12);
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
        color: #00E5B0 !important;
        font-weight: 600 !important;
    }

    /* Kartu Metrik (st.metric) bergaya glass card gelap */
    [data-testid="stMetric"] {
        background-color: #0E1A26;
        padding: 18px 20px;
        border-radius: 16px;
        border: 1px solid rgba(0, 229, 176, 0.18);
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    }
    [data-testid="stMetricLabel"] p {
        color: #94A3B8 !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    [data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricDelta"] svg,
    [data-testid="stMetricDelta"] div {
        color: #00E5B0 !important;
    }

    /* PERBAIKAN KONTRAS: Kotak st.info, st.warning, st.success */
    [data-testid="stAlert"] {
        background-color: #0E1A26 !important;
        border: 1px solid rgba(0, 229, 176, 0.28) !important;
        border-radius: 14px !important;
        color: #F1F5F9 !important;
    }
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] li,
    [data-testid="stAlert"] strong,
    [data-testid="stAlert"] span {
        color: #F1F5F9 !important;
    }
    [data-testid="stAlert"] code {
        background-color: rgba(0, 229, 176, 0.15) !important;
        color: #00E5B0 !important;
        padding: 2px 6px;
        border-radius: 6px;
    }

    /* Blok st.code */
    [data-testid="stCodeBlock"], pre {
        background-color: #0E1A26 !important;
        border: 1px solid rgba(148, 163, 184, 0.2) !important;
        border-radius: 12px !important;
    }

    /* Garis pembatas */
    hr {
        border-color: rgba(148, 163, 184, 0.15) !important;
    }

    /* Tombol bergaya emerald */
    .stButton > button {
        background-color: #00E5B0;
        color: #070E15 !important;
        border-radius: 10px;
        border: none;
        padding: 0.5rem 1.4rem;
        font-weight: 700;
    }
    .stButton > button:hover {
        background-color: #00C497;
        color: #070E15 !important;
    }
</style>
""", unsafe_allow_html=True)

# Load Dataset (dengan cache agar ringan)
@st.cache_data
def load_data():
    return pd.read_csv("data_turbin.csv")

df = load_data()

# --- SIDEBAR NAVIGASI (8 MENU SESUAI PANDUAN) ---
st.sidebar.markdown("""
<div style="display: flex; align-items: center; gap: 10px; padding: 6px 4px 16px 4px;">
    <div style="
        background: linear-gradient(135deg, #00E5B0, #0EA5E9);
        width: 34px; height: 34px; border-radius: 10px;
        display: flex; align-items: center; justify-content: center;
        font-size: 18px; color: #070E15; font-weight: 800;
    ">⚡</div>
    <div>
        <div style="color: #F8FAFC; font-weight: 700; font-size: 17px; line-height: 1.1;">TurbineVision</div>
        <div style="color: #64748B; font-size: 11px;">Kelompok 04 • AI Dashboard</div>
    </div>
</div>
""", unsafe_allow_html=True)

menu = st.sidebar.radio(
    "Navigasi",
    [
        "1. Overview",
        "2. Dataset Explorer",
        "3. GA Optimization",
        "4. PSO Optimization",
        "5. Neural Network",
        "6. Fuzzy Inference",
        "7. Prediction / Simulation",
        "8. Model Comparison"
    ],
    label_visibility="collapsed"
)

# Kartu status AI di pojok kiri bawah
st.sidebar.markdown("""
<div style="
    background: linear-gradient(180deg, #0E1E2B 0%, #09131C 100%);
    border: 1px solid rgba(0, 229, 176, 0.25);
    border-radius: 16px;
    padding: 16px;
    margin-top: 24px;
">
    <div style="color: #00E5B0; font-size: 11px; font-weight: 700; letter-spacing: 0.8px; text-transform: uppercase;">
        ● AI PIPELINE STATUS
    </div>
    <div style="color: #F8FAFC; font-weight: 700; font-size: 16px; margin-top: 4px; margin-bottom: 8px;">
        FULL SYSTEM ACTIVE
    </div>
    <div style="color: #94A3B8; font-size: 12px; line-height: 1.5; margin-bottom: 12px;">
        GA, PSO, 4 Model NN, Fuzzy Mamdani & Simulasi Real-Time siap digunakan.
    </div>
    <div style="
        background-color: rgba(0, 229, 176, 0.14);
        border: 1px solid rgba(0, 229, 176, 0.4);
        color: #00E5B0;
        text-align: center;
        padding: 6px 10px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 12px;
    ">
        ITK • Kelas B • Kel 04
    </div>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 1. OVERVIEW
# ==========================================
if menu == "1. Overview":
    st.title("Prediksi Emisi Gas Turbin (CO & NOx)")
    st.caption("Pendekatan Hybrid: Genetic Algorithm, PSO, Neural Network & Fuzzy Logic")
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Informasi Proyek")
        st.write(
            "**Topik:** Prediksi emisi karbon monoksida (CO) dan nitrogen oksida (NOx) "
            "pada pembangkit listrik turbin gas berdasarkan 9 parameter sensor operasional."
        )
        st.write(
            "**Sumber Dataset:** UCI Machine Learning Repository — *Gas Turbine CO and NOx Emission Data Set* "
            "(digabungkan dari periode 2011–2015)."
        )
        st.write(
            "**Tujuan:** Mengoptimalkan seleksi fitur sensor menggunakan GA, melakukan *tuning hyperparameter* "
            "Neural Network menggunakan PSO, serta memberikan klasifikasi/keputusan tingkat emisi menggunakan Fuzzy Inference."
        )

    with col2:
        st.markdown("### Anggota Kelompok 04")
        st.markdown(
            """
- **Anggota 1:** AZKA BRAMANTYO FATHORIQ ALGIFARI (NIM 04241015)
- **Anggota 2:** ABDUL KAHFI (NIM 04231001)
- **Anggota 3:** DAFA VIERI RISKY FITRAH (NIM 04231016)
- **Anggota 4:** YOGI LAMBANG PRATAMA (NIM 04231091)
            """
        )

    st.divider()
    st.markdown("### Diagram Alur Sistem")
    st.code(
        "Dataset UCI (9 Sensor) ──► EDA & Preprocessing ──► GA (Seleksi Fitur) "
        "──► PSO (Tuning NN) ──► Neural Network (Prediksi CO & NOx) "
        "──► Fuzzy Inference (Keputusan Tingkat Emisi)",
        language="text"
    )

# ==========================================
# 2. DATASET EXPLORER (W12)
# ==========================================
elif menu == "2. Dataset Explorer":
    st.title("Dataset Explorer (Progres Minggu 12)")

    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Baris (Sampel)", f"{df.shape[0]:,}")
    c2.metric("Jumlah Kolom", df.shape[1])
    c3.metric("Total Missing Values", int(df.isnull().sum().sum()))

    st.subheader("1. Pratinjau Dataset (10 Baris Pertama)")
    st.dataframe(df.head(10), use_container_width=True)

    col_stat, col_null = st.columns([2, 1])
    with col_stat:
        st.subheader("2. Statistik Deskriptif")
        st.dataframe(df.describe(), use_container_width=True)
    with col_null:
        st.subheader("3. Cek Missing Values")
        null_df = pd.DataFrame({
            "Kolom": df.columns,
            "Missing Values": df.isnull().sum().values
        })
        st.dataframe(null_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("4. Distribusi Target & Korelasi Fitur")
    col_img1, col_img2 = st.columns(2)
    with col_img1:
        st.image(
            "W12_EDA_BASELINE_NN_KEL4/distribusi_emisi_(NOX&CO).png",
            caption="Distribusi Emisi Gas Turbin (CO & NOx)",
            use_container_width=True
        )
    with col_img2:
        st.image(
            "W12_EDA_BASELINE_NN_KEL4/matriks_korelasi sensor dan terget emisi.png",
            caption="Matriks Korelasi Sensor dan Target Emisi",
            use_container_width=True
        )

# ==========================================
# 3. GA OPTIMIZATION (W13)
# ==========================================
elif menu == "3. GA Optimization":
    st.title("Genetic Algorithm (GA) Feature Selection (Progres Minggu 13)")

    st.markdown("### 1. Representasi Kromosom & Fungsi Fitness")
    col_info1, col_info2 = st.columns(2)
    with col_info1:
        st.info(
            "**Representasi Kromosom:** Biner 9-bit (mewakili 9 sensor: `AT, AP, AH, AFDP, GTEP, TIT, TAT, TEY, CDP`). "
            "Nilai `1` berarti fitur dipilih, `0` berarti dieliminasi."
        )
    with col_info2:
        st.info(
            "**Fungsi Fitness:** Meminimalkan *Validation MSE* sekaligus memberi penalti jumlah fitur "
            "agar menghasilkan subset sensor paling ringkas dan akurat (dievaluasi di Validation Set, bebas kebocoran Test Set)."
        )

    st.subheader("2. Ringkasan Fitur Terpilih (Seed Terbaik: 91)")
    col_ga1, col_ga2, col_ga3 = st.columns(3)
    col_ga1.metric("Fitur Awal (Baseline)", "9 Sensor")
    col_ga2.metric("Fitur Terpilih (GA)", "7 Sensor", delta="-2 Sensor")
    col_ga3.metric("Sensor Dieliminasi", "TEY, CDP")

    st.divider()
    st.subheader("3. Kurva Konvergensi Fitness GA")
    st.image(
        "W13_GA_FEATURE_SELECTION_KEL4/ga_convergence.png",
        caption="Kurva Konvergensi Fitness GA (Best Fitness vs Average Fitness)",
        use_container_width=True
    )

    st.divider()
    st.subheader("4. Hasil Eksperimen Multi-Seed (4 Seed NIM Kelompok)")
    df_seeds = pd.DataFrame({
        "Seed": [15, 1, 16, 91],
        "Jumlah Fitur": [6, 7, 6, 7],
        "Fitur Terpilih": [
            "AT, AP, AFDP, TIT, TAT, CDP",
            "AT, AH, AFDP, TIT, TAT, TEY, CDP",
            "AT, AH, AFDP, TIT, TAT, TEY",
            "AT, AP, AH, AFDP, GTEP, TIT, TAT"
        ],
        "Best Fitness": [0.79717, 0.80914, 0.80782, 0.80971],
        "Val MSE": [0.24778, 0.22810, 0.23123, 0.22724]
    })
    st.dataframe(df_seeds, use_container_width=True, hide_index=True)

# ==========================================
# 4. PSO OPTIMIZATION (W14)
# ==========================================
elif menu == "4. PSO Optimization":
    st.title("Particle Swarm Optimization (PSO) — Tuning Hyperparameter")
    st.write(
        "Optimasi *hyperparameter* Neural Network (jumlah neuron, *learning rate*, dan *batch size*) "
        "menggunakan algoritma PSO dengan evaluasi pada *Validation Set* (Seed 91)."
    )

    st.subheader("1. Search Space & Parameter PSO")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.info(
            "**Search Space Hyperparameter:**\n"
            "* Neuron Layer 1: `32 – 128`\n"
            "* Neuron Layer 2: `16 – 64`\n"
            "* Learning Rate: `0.0005 – 0.0100`\n"
            "* Batch Size: `32 – 128`"
        )
    with col_s2:
        st.info(
            "**Konfigurasi PSO:**\n"
            "* Jumlah Partikel: `8`\n"
            "* Jumlah Iterasi: `10`\n"
            "* Inersia (w): `0.7`, Kognitif (c1): `1.5`, Sosial (c2): `1.5`"
        )

    st.subheader("2. Hyperparameter Terbaik Hasil PSO")
    df_pso_params = pd.DataFrame({
        "Skenario Model": ["PSO + NN (9 Fitur)", "GA + PSO + NN (7 Fitur)"],
        "Neuron Layer 1": [110, 65],
        "Neuron Layer 2": [47, 36],
        "Learning Rate": [0.00305, 0.00679],
        "Batch Size": [117, 89]
    })
    st.dataframe(df_pso_params, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("3. Kurva Konvergensi gbest PSO")
    st.image(
        "W14_PSO_TUNING_KEL/pso_convergence.png",
        caption="Kurva Konvergensi Best Validation MSE (gbest) per Iterasi",
        use_container_width=True
    )

# ==========================================
# 5. NEURAL NETWORK (REVISI: HIDDEN LAYERS + FORECASTING)
# ==========================================
elif menu == "5. Neural Network":
    st.title("Arsitektur & Forecasting Neural Network")

    st.subheader("1. Detail Arsitektur & Hidden Layers")
    col_arch1, col_arch2 = st.columns(2)
    with col_arch1:
        st.code(
            "Input Layer        : 9 Fitur Sensor (atau 7 Fitur GA)\n"
            "Hidden Layer 1     : Dense(64, activation='relu')\n"
            "Hidden Layer 2     : Dense(32, activation='relu')\n"
            "Hidden Layer 3     : Dense(16, activation='relu')\n"
            "Output Layer       : Dense(2, activation='linear') -> [CO, NOx]",
            language="text"
        )
    with col_arch2:
        df_layers = pd.DataFrame({
            "Model": ["Baseline NN", "GA + NN", "PSO + NN", "GA + PSO + NN"],
            "Input": ["9 Fitur", "7 Fitur", "9 Fitur", "7 Fitur"],
            "Hidden Layers": ["64 → 32 → 16 (ReLU)", "64 → 32 → 16 (ReLU)", "110 → 47 (ReLU)", "65 → 36 (ReLU)"],
            "Output": ["2 (CO, NOx)"] * 4
        })
        st.dataframe(df_layers, use_container_width=True, hide_index=True)

    st.subheader("2. Metrik Pengujian Baseline NN")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("CO RMSE", "1.1451")
    m2.metric("CO R²", "0.7588")
    m3.metric("NOx RMSE", "4.1992")
    m4.metric("NOx R²", "0.8669")

    e1, e2, e3 = st.columns(3)
    e1.metric("Val Loss (MSE)", "0.1697")
    e2.metric("CO MSE (Test)", "1.3113")
    e3.metric("NOx MSE (Test)", "17.6333")

    st.divider()
    st.subheader("3. Grafik Forecasting: Aktual (Sebelum NN) vs Prediksi (Setelah NN)")
    models, sc_all, sc_ga, sc_y = load_inference_artifacts()
    n_sample = st.slider("Jumlah Sampel Data Uji untuk Grafik:", 50, 300, 100, step=25)
    df_sample = df.tail(n_sample).reset_index(drop=True)

    all_cols = ['AT', 'AP', 'AH', 'AFDP', 'GTEP', 'TIT', 'TAT', 'TEY', 'CDP']
    X_sample_s = sc_all.transform(df_sample[all_cols].values)
    pred_nn = sc_y.inverse_transform(models["PSO + NN (9 Fitur)"].predict(X_sample_s, verbose=0))

    c_co, c_nox = st.columns(2)
    with c_co:
        st.markdown("**Forecasting Emisi CO (mg/m³)**")
        df_co_plot = pd.DataFrame({
            "CO Aktual (Sebelum NN)": df_sample["CO"].values,
            "CO Prediksi (Setelah NN)": pred_nn[:, 0]
        })
        st.line_chart(df_co_plot)
    with c_nox:
        st.markdown("**Forecasting Emisi NOx (mg/m³)**")
        df_nox_plot = pd.DataFrame({
            "NOx Aktual (Sebelum NN)": df_sample["NOX"].values,
            "NOx Prediksi (Setelah NN)": pred_nn[:, 1]
        })
        st.line_chart(df_nox_plot)

    st.divider()
    st.subheader("4. Kurva Training & Validation Loss")
    st.image(
        "W12_EDA_BASELINE_NN_KEL4/basline_NN.png",
        caption="Kurva Loss Pelatihan Baseline NN (9 Fitur)",
        use_container_width=True
    )

# ==========================================
# 6. FUZZY INFERENCE (REVISI: FORMULA INDEKS RISIKO)
# ==========================================
elif menu == "6. Fuzzy Inference":
    st.title("Fuzzy Inference System (FIS — Mamdani)")
    st.write(
        "Lapisan pengambilan keputusan berbasis logika fuzzy Mamdani untuk mengonversi hasil prediksi "
        "emisi **CO** dan **NOx** menjadi **Indeks Risiko Emisi (0–100)** dan rekomendasi operasional."
    )

    st.subheader("1. Membership Function Plots")
    st.image(
        "W15_FUZZY_INTEGRATION_KEL4/fuzzy_membership.png",
        caption="Fungsi Keanggotaan Input (CO, NOx) dan Output (Indeks Risiko Emisi)",
        use_container_width=True
    )

    st.divider()
    st.subheader("2. Formula Matematis Indeks Risiko Emisi (Mamdani)")
    st.write("Perhitungan **Indeks Risiko Emisi ($Z^*$)** dilakukan melalui 3 tahap matematis:")
    st.markdown("**a. Implikasi Aturan (Operator MIN):**")
    st.latex(r"\alpha_k = \min\big(\mu_{\text{CO}}(x_{\text{CO}}),\; \mu_{\text{NOx}}(x_{\text{NOx}})\big)")
    st.markdown("**b. Agregasi Output (Operator MAX):**")
    st.latex(r"\mu_{\text{agg}}(z) = \max\Big(\min(\alpha_{\text{Aman}}, \mu_{\text{Aman}}(z)),\; \min(\alpha_{\text{Waspada}}, \mu_{\text{Waspada}}(z)),\; \min(\alpha_{\text{Bahaya}}, \mu_{\text{Bahaya}}(z))\Big)")
    st.markdown("**c. Defuzzifikasi Centroid (Indeks Risiko Emisi, rentang 0–100):**")
    st.latex(r"Z^* = \frac{\sum_{i=1}^{N} z_i \cdot \mu_{\text{agg}}(z_i)}{\sum_{i=1}^{N} \mu_{\text{agg}}(z_i)}")
    st.info("**Kategori Keputusan:** $Z^* < 40$ = **AMAN (Normal)** | $40 \\le Z^* < 70$ = **WASPADA (Perlu Tuning)** | $Z^* \\ge 70$ = **BAHAYA (Kritis)**.")

    st.divider()
    st.subheader("3. Rule Base (9 Aturan Mamdani)")
    df_rules = pd.DataFrame({
        "Rule": [f"R{i}" for i in range(1, 10)],
        "CO": ["Rendah", "Rendah", "Rendah", "Sedang", "Sedang", "Sedang", "Tinggi", "Tinggi", "Tinggi"],
        "NOx": ["Rendah", "Sedang", "Tinggi", "Rendah", "Sedang", "Tinggi", "Rendah", "Sedang", "Tinggi"],
        "Keputusan Risiko": ["Aman", "Aman", "Waspada", "Aman", "Waspada", "Bahaya", "Waspada", "Bahaya", "Bahaya"]
    })
    st.dataframe(df_rules, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("4. Validasi Konsistensi Rule & Skenario Ekstrem")
    df_uji = pd.DataFrame({
        "Skenario": [
            "Skenario 1: Sangat Rendah (Ekstrem Aman)",
            "Skenario 2: Normal Operasi",
            "Skenario 3: CO Sedang, NOx Sedang",
            "Skenario 4: CO Rendah, NOx Ekstrem Tinggi",
            "Skenario 5: CO Ekstrem Tinggi, NOx Tinggi"
        ],
        "CO (mg/m³)": [0.5, 1.8, 4.5, 1.0, 12.0],
        "NOx (mg/m³)": [45.0, 65.0, 75.0, 110.0, 105.0],
        "Skor Risiko": [18.06, 20.96, 55.00, 55.00, 85.82],
        "Keputusan Fuzzy": ["AMAN (Normal)", "AMAN (Normal)", "WASPADA (Perlu Tuning)", "WASPADA (Perlu Tuning)", "BAHAYA (Kritis)"]
    })
    st.dataframe(df_uji, use_container_width=True, hide_index=True)

# ==========================================
# 7. PREDICTION / SIMULATION (REVISI: 4 MODEL LENGKAP)
# ==========================================
elif menu == "7. Prediction / Simulation":
    st.title("Simulasi & Prediksi Emisi Real-Time (4 Model)")
    st.write("Pipeline *end-to-end*: **Input Sensor → Prediksi 4 Model NN → Keputusan Fuzzy Mamdani**.")

    models, sc_all, sc_ga, sc_y = load_inference_artifacts()

    pilihan_model = st.selectbox(
        "Pilih Model Inference:",
        [
            "Baseline NN (9 Fitur)",
            "GA + NN (7 Fitur)",
            "PSO + NN (9 Fitur)",
            "GA + PSO + NN (7 Fitur)"
        ]
    )

    if pilihan_model not in models:
        st.warning(f"File model untuk **{pilihan_model}** belum diunggah ke folder `W15_FUZZY_INTEGRATION_KEL4/`. Unggah file `.h5`-nya terlebih dahulu.")
    else:
        model_aktif = models[pilihan_model]
        pakai_9_fitur = "9 Fitur" in pilihan_model

        tab_manual, tab_csv = st.tabs(["Input Manual Sensor", "Unggah File CSV (Batch)"])

        with tab_manual:
            c1, c2, c3 = st.columns(3)
            AT   = c1.number_input("AT (Ambient Temp, °C)", value=float(df['AT'].mean()))
            AP   = c2.number_input("AP (Ambient Pressure, mbar)", value=float(df['AP'].mean()))
            AH   = c3.number_input("AH (Ambient Humidity, %)", value=float(df['AH'].mean()))
            AFDP = c1.number_input("AFDP (Air Filter Diff Press)", value=float(df['AFDP'].mean()))
            GTEP = c2.number_input("GTEP (Gas Turbine Exhaust Press)", value=float(df['GTEP'].mean()))
            TIT  = c3.number_input("TIT (Turbine Inlet Temp, °C)", value=float(df['TIT'].mean()))
            TAT  = c1.number_input("TAT (Turbine After Temp, °C)", value=float(df['TAT'].mean()))
            TEY  = c2.number_input("TEY (Turbine Energy Yield)", value=float(df['TEY'].mean()))
            CDP  = c3.number_input("CDP (Compressor Discharge Press)", value=float(df['CDP'].mean()))

            if st.button("Jalankan Prediksi & Keputusan Fuzzy"):
                if pakai_9_fitur:
                    X_in = sc_all.transform([[AT, AP, AH, AFDP, GTEP, TIT, TAT, TEY, CDP]])
                else:
                    X_in = sc_ga.transform([[AT, AP, AH, AFDP, GTEP, TIT, TAT]])

                pred = sc_y.inverse_transform(model_aktif.predict(X_in, verbose=0))[0]
                co_pred, nox_pred = float(pred[0]), float(pred[1])
                skor, status, rek = fuzzy_emission_decision(co_pred, nox_pred)

                st.divider()
                r1, r2, r3 = st.columns(3)
                r1.metric("Prediksi CO", f"{co_pred:.2f} mg/m³")
                r2.metric("Prediksi NOx", f"{nox_pred:.2f} mg/m³")
                r3.metric("Skor Risiko Fuzzy", f"{skor} / 100")

                if "AMAN" in status:
                    st.success(f"**[{pilihan_model}] Keputusan Fuzzy: {status}** — {rek}")
                elif "WASPADA" in status:
                    st.warning(f"**[{pilihan_model}] Keputusan Fuzzy: {status}** — {rek}")
                else:
                    st.error(f"**[{pilihan_model}] Keputusan Fuzzy: {status}** — {rek}")

        with tab_csv:
            st.write("Unggah file CSV yang memiliki kolom sensor (`AT, AP, AH, AFDP, GTEP, TIT, TAT, TEY, CDP`).")
            uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
            if uploaded is not None:
                df_in = pd.read_csv(uploaded)
                if pakai_9_fitur:
                    cols = ['AT', 'AP', 'AH', 'AFDP', 'GTEP', 'TIT', 'TAT', 'TEY', 'CDP']
                    pred_s = model_aktif.predict(sc_all.transform(df_in[cols].values), verbose=0)
                else:
                    cols = ['AT', 'AP', 'AH', 'AFDP', 'GTEP', 'TIT', 'TAT']
                    pred_s = model_aktif.predict(sc_ga.transform(df_in[cols].values), verbose=0)

                preds = sc_y.inverse_transform(pred_s)
                df_in["Pred_CO"] = np.round(preds[:, 0], 2)
                df_in["Pred_NOx"] = np.round(preds[:, 1], 2)
                fuzzy_res = [fuzzy_emission_decision(c, n) for c, n in zip(preds[:, 0], preds[:, 1])]
                df_in["Skor_Risiko"] = [r[0] for r in fuzzy_res]
                df_in["Keputusan_Fuzzy"] = [r[1] for r in fuzzy_res]
                st.dataframe(df_in.head(50), use_container_width=True)

# ==========================================
# 8. MODEL COMPARISON (4 MODEL LENGKAP)
# ==========================================
elif menu == "8. Model Comparison":
    st.title("Perbandingan Performa 4 Model")
    st.write(
        "Perbandingan eksperimental seluruh konfigurasi wajib: "
        "**Baseline NN**, **GA + NN**, **PSO + NN**, dan **GA + PSO + NN** pada *Test Set* yang sama."
    )

    df_comp = pd.DataFrame({
        "Model": [
            "Baseline NN (9 Fitur)",
            "GA + NN (7 Fitur)",
            "PSO + NN (9 Fitur)",
            "GA + PSO + NN (7 Fitur)"
        ],
        "Jumlah Fitur": [9, 7, 9, 7],
        "Waktu Latih (detik)": [90.62, 85.55, 26.72, 28.37],
        "Val Loss (MSE)": [0.1697, 0.1740, 0.1989, 0.2085],
        "CO MSE": [1.3113, 1.2925, 1.0084, 1.0648],
        "CO RMSE": [1.1451, 1.1369, 1.0042, 1.0319],
        "CO R²": [0.7588, 0.7623, 0.7885, 0.7766],
        "NOx MSE": [17.6333, 20.9361, 18.3312, 19.6435],
        "NOx RMSE": [4.1992, 4.5756, 4.2815, 4.4321],
        "NOx R²": [0.8669, 0.8420, 0.8610, 0.8511]
    })
    st.dataframe(df_comp, use_container_width=True, hide_index=True)

    st.success(
        "**Kesimpulan Sementara:** Model **PSO + NN (9 Fitur)** menghasilkan performa terbaik untuk prediksi CO "
        "(RMSE terendah `1.0042`, R² tertinggi `0.7885`) sekaligus memangkas waktu pelatihan hingga **70% lebih cepat** "
        "dibandingkan Baseline NN. Sementara **GA + PSO + NN (7 Fitur)** menawarkan keseimbangan efisiensi sensor dan kecepatan latih."
    )

    st.divider()
    st.subheader("Visualisasi Perbandingan: Baseline NN vs GA + NN")
    st.image(
        "W13_GA_FEATURE_SELECTION_KEL4/ga_vs_baseline.png",
        caption="Perbandingan Akurasi (R²) & Waktu Pelatihan: Baseline NN vs GA+NN",
        use_container_width=True
    )
