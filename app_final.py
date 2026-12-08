import io
import warnings
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Peramalan IHSG | ARIMA vs ARIMAX",
    page_icon="📈",
    layout="wide",
)

# Tema visual dashboard: financial analytics dark navy
st.markdown(
    """
    <style>
    :root {
        --app-bg: #0b1220;
        --panel-bg: #111c2e;
        --panel-soft: #16243a;
        --accent: #38bdf8;
        --accent-2: #2dd4bf;
        --text-main: #e8eef7;
        --text-muted: #9aabc2;
        --line: rgba(148, 163, 184, .18);
    }
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at 78% 0%, rgba(14, 165, 233, .10), transparent 30%),
            linear-gradient(145deg, #0b1220 0%, #0e1728 55%, #0b1220 100%);
        color: var(--text-main);
    }
    [data-testid="stHeader"] { background: rgba(11, 18, 32, .82); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101b2d 0%, #0c1524 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { background: transparent; }
    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3 { color: var(--text-main) !important; letter-spacing: -.025em; }
    p, label, [data-testid="stMarkdownContainer"] { color: inherit; }
    .hero-panel {
        padding: 1.45rem 1.65rem;
        margin: .25rem 0 1.4rem 0;
        border: 1px solid rgba(56, 189, 248, .24);
        border-radius: 18px;
        background: linear-gradient(115deg, rgba(17, 28, 46, .98), rgba(20, 43, 66, .88));
        box-shadow: 0 14px 38px rgba(0, 0, 0, .20);
    }
    .hero-kicker {
        color: #67e8f9;
        font-size: .76rem;
        font-weight: 750;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: .45rem;
    }
    .hero-title {
        color: #f1f5f9;
        font-size: clamp(1.7rem, 3vw, 2.55rem);
        line-height: 1.12;
        font-weight: 800;
        margin: 0;
    }
    .hero-subtitle {
        color: #a9bbd1;
        margin-top: .65rem;
        font-size: .98rem;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(22, 36, 58, .95), rgba(17, 28, 46, .95));
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 15px 17px;
        box-shadow: 0 8px 22px rgba(0, 0, 0, .13);
    }
    [data-testid="stMetricLabel"] { color: #a9bbd1 !important; }
    [data-testid="stMetricValue"] { color: #f1f5f9 !important; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: .4rem;
        border-bottom: 1px solid var(--line);
    }
    [data-testid="stTabs"] button[role="tab"] {
        border-radius: 10px 10px 0 0;
        padding: .75rem 1rem;
        color: #a9bbd1;
        font-weight: 650;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #67e8f9;
        background: rgba(56, 189, 248, .09);
        border-bottom: 2px solid var(--accent);
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }
    [data-testid="stAlert"] { border-radius: 13px; }
    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        border: 1px solid rgba(56, 189, 248, .35);
        font-weight: 700;
        transition: all .18s ease;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0284c7, #0d9488);
        color: white;
        border: 0;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #67e8f9;
        transform: translateY(-1px);
    }
    [data-testid="stFileUploader"] {
        border: 1px dashed rgba(56, 189, 248, .4);
        border-radius: 13px;
        padding: .4rem;
        background: rgba(17, 28, 46, .45);
    }
    hr { border-color: var(--line) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

plt.rcParams.update({
    "figure.facecolor": "#111c2e",
    "axes.facecolor": "#111c2e",
    "axes.edgecolor": "#718096",
    "axes.labelcolor": "#dbe7f5",
    "xtick.color": "#b8c7d9",
    "ytick.color": "#b8c7d9",
    "text.color": "#e8eef7",
    "grid.color": "#52647c",
    "grid.alpha": 0.28,
    "legend.facecolor": "#16243a",
    "legend.edgecolor": "#334155",
})

# Konfigurasi mengikuti notebook terbaru Code (1).ipynb
VARIABEL_AWAL = ["IHSG", "USDIDR", "SP500", "VIX"]
EXOG = ["USDIDR_lag1", "SP500_lag1", "VIX_lag1"]
VARIABEL_FINAL = ["IHSG"] + EXOG
KANDIDAT_ORDE = [
    (0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1),
    (2, 1, 0), (0, 1, 2), (2, 1, 1), (1, 1, 2),
    (2, 1, 2), (3, 1, 0), (0, 1, 3), (5, 1, 0), (0, 1, 5),
]
ORDE_FINAL = (5, 1, 0)
DEFAULT_CSV = "dataset_ihsg_eksogen.csv"


def interpret_pvalue(p_value: float, test_name: str) -> str:
    """Interpretasi ringkas sesuai hipotesis nol masing-masing uji."""
    if test_name == "ADF":
        return (
            "Stasioner menurut ADF (tolak H0 akar unit)."
            if p_value < 0.05
            else "Belum stasioner menurut ADF (gagal menolak H0 akar unit)."
        )
    if test_name == "KPSS":
        return (
            "Tidak stasioner menurut KPSS (tolak H0 stasioneritas)."
            if p_value < 0.05
            else "Stasioner menurut KPSS (gagal menolak H0 stasioneritas)."
        )
    if test_name == "Ljung-Box":
        return (
            "Tidak ditemukan bukti autokorelasi residual pada lag yang diuji."
            if p_value >= 0.05
            else "Masih terdapat indikasi autokorelasi residual pada lag yang diuji."
        )
    if test_name == "ARCH-LM":
        return (
            "Tidak ditemukan bukti efek ARCH pada lag yang diuji."
            if p_value >= 0.05
            else "Terdapat indikasi heteroskedastisitas bersyarat/efek ARCH."
        )
    return "Interpretasi tidak tersedia."


def format_test_pvalue(value: float, test_name: str) -> str:
    """Hindari kesan presisi palsu pada p-value yang dibatasi tabel."""
    value = float(value)
    if test_name == "KPSS":
        if value <= 0.0100001:
            return "≤ 0,01"
        if value >= 0.099999:
            return "≥ 0,10"
    if value < 0.00005:
        return "< 0,0001"
    return f"{value:.4f}".replace(".", ",")


def joint_stationarity_conclusion(adf_p: float, kpss_p: float) -> tuple[str, str]:
    """Gabungkan keputusan ADF dan KPSS berdasarkan H0 yang berlawanan."""
    adf_reject = float(adf_p) < 0.05
    kpss_reject = float(kpss_p) < 0.05
    if adf_reject and not kpss_reject:
        return (
            "Didukung stasioner",
            "ADF menolak H0 akar unit dan KPSS gagal menolak H0 stasioneritas."
        )
    if not adf_reject and kpss_reject:
        return (
            "Didukung tidak stasioner",
            "ADF gagal menolak H0 akar unit dan KPSS menolak H0 stasioneritas."
        )
    if adf_reject and kpss_reject:
        return (
            "Hasil pengujian bertentangan",
            "ADF dan KPSS sama-sama menolak H0 masing-masing. Periksa spesifikasi deterministik, pola tren, dan karakteristik data."
        )
    return (
        "Belum konklusif",
        "ADF dan KPSS sama-sama gagal menolak H0 masing-masing. Bukti kedua uji belum memberikan kesimpulan yang tegas."
    )


@st.cache_data(show_spinner=False)
def load_and_prepare(file_bytes: bytes):
    df = pd.read_csv(io.BytesIO(file_bytes))
    required = ["Date"] + VARIABEL_AWAL
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    n_awal = len(df)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    invalid_dates = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    duplicate_dates = int(df["Date"].duplicated().sum())

    # Audit kualitas: hitung nilai kosong setelah konversi numerik juga,
    # sehingga teks/non-numerik yang berubah menjadi NaN ikut terdeteksi.
    missing_counts = {}
    nonpositive_counts = {}
    for col in VARIABEL_AWAL:
        numeric = pd.to_numeric(df[col], errors="coerce")
        missing_counts[col] = int(numeric.isna().sum())
        nonpositive_counts[col] = int((numeric.dropna() <= 0).sum())

    # Persis mengikuti notebook: forward-fill pada kalender penuh, baru shift(1).
    for col in ["USDIDR", "SP500", "VIX"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[f"{col}_lag1"] = df[col].ffill().shift(1)
    df["IHSG"] = pd.to_numeric(df["IHSG"], errors="coerce")

    df_kalender = df[df["IHSG"].notna()].reset_index(drop=True)
    n_kalender = len(df_kalender)
    final = (
        df_kalender[["Date"] + VARIABEL_FINAL]
        .dropna()
        .reset_index(drop=True)
    )
    quality = pd.DataFrame({
        "Pemeriksaan": [
            "Nilai kosong IHSG", "Nilai kosong USDIDR",
            "Nilai kosong SP500", "Nilai kosong VIX",
            "Nilai ≤ 0 IHSG", "Nilai ≤ 0 USDIDR",
            "Nilai ≤ 0 SP500", "Nilai ≤ 0 VIX",
            "Tanggal tidak valid", "Tanggal duplikat",
        ],
        "Jumlah": [
            int(missing_counts.get("IHSG", 0)),
            int(missing_counts.get("USDIDR", 0)),
            int(missing_counts.get("SP500", 0)),
            int(missing_counts.get("VIX", 0)),
            nonpositive_counts["IHSG"], nonpositive_counts["USDIDR"],
            nonpositive_counts["SP500"], nonpositive_counts["VIX"],
            invalid_dates, duplicate_dates,
        ],
    })
    return df, df_kalender, final, n_awal, n_kalender, quality


@st.cache_resource(show_spinner="Mengestimasi kandidat ARIMA dan ARIMAX...")
def fit_candidate_models(train: pd.DataFrame):
    rows_arima, rows_arimax = [], []
    for order in KANDIDAT_ORDE:
        model_df = order[0] + order[2]

        fit_a = SARIMAX(
            train["IHSG"], order=order
        ).fit(disp=False)
        lb_a = acorr_ljungbox(
            fit_a.resid.iloc[1:], lags=[10, 20],
            model_df=model_df, return_df=True
        )
        rows_arima.append({
            "Model": f"ARIMA{order}",
            "Jml_Param (k)": len(fit_a.params),
            "AIC": fit_a.aic, "BIC": fit_a.bic,
            "LB_p10": lb_a.loc[10, "lb_pvalue"],
            "LB_p20": lb_a.loc[20, "lb_pvalue"],
        })

        fit_x = SARIMAX(
            train["IHSG"], exog=train[EXOG], order=order
        ).fit(disp=False)
        lb_x = acorr_ljungbox(
            fit_x.resid.iloc[1:], lags=[10, 20],
            model_df=model_df, return_df=True
        )
        rows_arimax.append({
            "Model": f"ARIMAX{order}",
            "Jml_Param (k)": len(fit_x.params),
            "AIC": fit_x.aic, "BIC": fit_x.bic,
            "LB_p10": lb_x.loc[10, "lb_pvalue"],
            "LB_p20": lb_x.loc[20, "lb_pvalue"],
        })

    def format_candidates(rows):
        out = pd.DataFrame(rows)
        out["Selisih_AIC"] = out["AIC"] - out["AIC"].min()
        out["Selisih_BIC"] = out["BIC"] - out["BIC"].min()
        return out[
            ["Model", "Jml_Param (k)", "AIC", "Selisih_AIC",
             "BIC", "Selisih_BIC", "LB_p10", "LB_p20"]
        ].round(4)

    return format_candidates(rows_arima), format_candidates(rows_arimax)


@st.cache_resource(show_spinner="Mengestimasi model akhir ARIMA(5,1,0) dan ARIMAX(5,1,0)...")
def fit_final_models(train: pd.DataFrame):
    arima = SARIMAX(
        train["IHSG"], order=ORDE_FINAL
    ).fit(disp=False)
    arimax = SARIMAX(
        train["IHSG"], exog=train[EXOG], order=ORDE_FINAL
    ).fit(disp=False)
    return arima, arimax


def stationarity_table(train: pd.DataFrame):
    rows = []
    for col in VARIABEL_FINAL:
        series = train[col].astype(float)
        if (series <= 0).any():
            lam = np.nan
        else:
            _, lam = stats.boxcox(series)
        adf_level = adfuller(series, autolag="AIC")
        kp_level = kpss(series, regression="c", nlags="auto")
        diff = series.diff().dropna()
        adf_diff = adfuller(diff, autolag="AIC")
        kp_diff = kpss(diff, regression="c", nlags="auto")
        rows.append({
            "Variabel": col, "Lambda_BoxCox": lam,
            "ADF_Level": adf_level[0], "p_ADF_Level": adf_level[1],
            "KPSS_Level": kp_level[0], "p_KPSS_Level": kp_level[1],
            "ADF_Diff1": adf_diff[0], "p_ADF_Diff1": adf_diff[1],
            "KPSS_Diff1": kp_diff[0], "p_KPSS_Diff1": kp_diff[1],
        })
    return pd.DataFrame(rows).round(4)


def parameter_table(model):
    return pd.DataFrame({
        "Parameter": model.params.index,
        "Koefisien": model.params.values,
        "Std_Error": model.bse.values,
        "z_stat": model.zvalues.values,
        "p_value": model.pvalues.values,
    }).round(4)


def evaluation_table(actual, pred_a, pred_x):
    def metrics(y, p, name):
        mse = mean_squared_error(y, p)
        return {
            "Model": name,
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "MAPE (%)": mean_absolute_percentage_error(y, p) * 100,
        }
    return pd.DataFrame([
        metrics(actual, pred_a, f"ARIMA{ORDE_FINAL}"),
        metrics(actual, pred_x, f"ARIMAX{ORDE_FINAL}"),
    ]).round(4)


def make_excel(sheets: dict) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for sheet, frame in sheets.items():
            frame.to_excel(writer, sheet_name=sheet[:31], index=False)
    return buffer.getvalue()


# ------------------------------ Sidebar / data ------------------------------
st.sidebar.title("⚙️ Pengaturan Data")
uploaded = st.sidebar.file_uploader(
    "Upload dataset CSV",
    type=["csv"],
    help="Kolom wajib: Date, IHSG, USDIDR, SP500, VIX."
)

if uploaded is not None:
    file_bytes = uploaded.getvalue()
elif __import__("os").path.exists(DEFAULT_CSV):
    file_bytes = open(DEFAULT_CSV, "rb").read()
    st.sidebar.caption(f"Menggunakan `{DEFAULT_CSV}` dari repository.")
else:
    file_bytes = None

st.markdown(
    """
    <div class="hero-panel">
        <div class="hero-kicker">Quantitative Research · Indonesia Equity Market</div>
        <div class="hero-title">📈 Peramalan IHSG: ARIMA vs ARIMAX</div>
        <div class="hero-subtitle">
            Dashboard analisis deret waktu, diagnostik residual, evaluasi model,
            dan simulasi peramalan berbasis data historis.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if file_bytes is None:
    st.info("Upload `dataset_ihsg_eksogen.csv` melalui sidebar untuk memulai.")
    st.stop()

try:
    df_raw, df_calendar, final, n_awal, n_kalender, data_quality = load_and_prepare(file_bytes)
except Exception as exc:
    st.error(f"Gagal memproses dataset: {exc}")
    st.stop()

if len(final) < 50:
    st.error("Data siap analisis terlalu sedikit untuk estimasi model.")
    st.stop()

n_train = int(len(final) * 0.8)
train = final.iloc[:n_train].copy().reset_index(drop=True)
test = final.iloc[n_train:].copy().reset_index(drop=True)

with st.sidebar:
    st.divider()
    st.write("**Konfigurasi penelitian**")
    st.metric("Proporsi latih / uji", "80% / 20%")
    st.metric("Orde model akhir", "(5, 1, 0)")

tabs = st.tabs([
    "1 · Data", "2 · Stasioneritas", "3 · Pemilihan Model",
    "4 · Evaluasi", "5 · Ramalan"
])

# -------------------------------- Tab 1 ---------------------------------------
with tabs[0]:
    st.subheader("Gambaran data dan statistik deskriptif")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Baris awal", f"{n_awal:,}")
    c2.metric("Hari perdagangan IHSG", f"{n_kalender:,}")
    c3.metric("Siap analisis", f"{len(final):,}")
    c4.metric("Data latih (80%)", f"{len(train):,}")
    c5.metric("Data uji (20%)", f"{len(test):,}")
    st.caption(
        f"Latih: {train.Date.min().date()} – {train.Date.max().date()} · "
        f"Uji: {test.Date.min().date()} – {test.Date.max().date()}"
    )
    with st.expander("Audit kualitas dataset mentah"):
        st.dataframe(data_quality, use_container_width=True, hide_index=True)
        st.caption(
            "Pemeriksaan dilakukan sebelum pembentukan variabel lag. Baris tanggal "
            "duplikat tidak dihapus otomatis agar preprocessing tidak diam-diam "
            "mengubah struktur data sumber; periksa jika jumlahnya tidak nol."
        )
    st.info(
        "Preprocessing mengikuti notebook: variabel eksogen di-forward-fill "
        "pada kalender penuh, kemudian digeser satu sesi (shift 1), lalu "
        "baris diselaraskan pada tanggal IHSG."
    )

    desc = final[VARIABEL_FINAL].describe().T
    desc["median"] = final[VARIABEL_FINAL].median()
    desc = desc[["count", "mean", "median", "std", "min", "25%", "50%", "75%", "max"]]
    st.markdown("#### Statistik deskriptif data selaras")
    st.dataframe(desc.round(4), use_container_width=True)

    st.markdown("#### Korelasi Pearson — level")
    corr_level = final[VARIABEL_FINAL].corr()
    st.dataframe(corr_level.round(4), use_container_width=True)
    st.caption("Korelasi menggambarkan hubungan linear, bukan sebab-akibat.")

    st.markdown("#### Korelasi Pearson — differencing orde 1")
    corr_diff = final[VARIABEL_FINAL].diff().dropna().corr()
    st.dataframe(corr_diff.round(4), use_container_width=True)

    st.markdown("#### Grafik deret waktu")
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    for ax, col in zip(axes, VARIABEL_FINAL):
        ax.plot(final["Date"], final[col], linewidth=0.9)
        ax.set_ylabel(col)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Interpretasi")
    st.write(
        f"Dataset berisi {n_awal:,} baris awal. Setelah dibatasi pada kalender "
        f"perdagangan IHSG terdapat {n_kalender:,} observasi, dan setelah "
        f"penyelarasan variabel eksogen lag 1 tersedia {len(final):,} observasi. "
        f"Pembagian kronologis menghasilkan {len(train):,} data latih dan "
        f"{len(test):,} data uji. Statistik di atas dihitung dari data final "
        "yang benar-benar digunakan dalam pemodelan."
    )

# ------------------------------- Tab 2 ----------------------------------------
with tabs[1]:
    st.subheader("Transformasi Box-Cox dan uji stasioneritas")
    with st.spinner("Menghitung Box-Cox, ADF, dan KPSS..."):
        st_table = stationarity_table(train)

    display_stationarity = st_table.copy()
    for col, test_name in [
        ("p_KPSS_Level", "KPSS"), ("p_KPSS_Diff1", "KPSS"),
        ("p_ADF_Level", "ADF"), ("p_ADF_Diff1", "ADF"),
    ]:
        display_stationarity[col] = display_stationarity[col].map(
            lambda value, name=test_name: format_test_pvalue(value, name)
        )
    st.dataframe(display_stationarity, use_container_width=True, hide_index=True)
    st.caption(
        "ADF: H0 mengandung akar unit. KPSS: H0 stasioner. "
        "Taraf signifikansi 5%. P-value KPSS dari tabel kritis dibatasi pada "
        "≤ 0,01 atau ≥ 0,10; nilai tersebut bukan estimasi presisi di luar rentang tabel."
    )

    st.markdown("#### Interpretasi per variabel")
    for _, row in st_table.iterrows():
        with st.expander(f"Interpretasi {row['Variabel']}"):
            level_label, level_detail = joint_stationarity_conclusion(
                row["p_ADF_Level"], row["p_KPSS_Level"]
            )
            diff_label, diff_detail = joint_stationarity_conclusion(
                row["p_ADF_Diff1"], row["p_KPSS_Diff1"]
            )
            st.markdown("**Pada level**")
            st.write(
                f"ADF p-value = {format_test_pvalue(row['p_ADF_Level'], 'ADF')}: "
                f"{interpret_pvalue(row['p_ADF_Level'], 'ADF')}"
            )
            st.write(
                f"KPSS p-value = {format_test_pvalue(row['p_KPSS_Level'], 'KPSS')}: "
                f"{interpret_pvalue(row['p_KPSS_Level'], 'KPSS')}"
            )
            st.info(f"Kesimpulan gabungan level: **{level_label}.** {level_detail}")

            st.markdown("**Setelah differencing orde 1**")
            st.write(
                f"ADF p-value = {format_test_pvalue(row['p_ADF_Diff1'], 'ADF')}: "
                f"{interpret_pvalue(row['p_ADF_Diff1'], 'ADF')}"
            )
            st.write(
                f"KPSS p-value = {format_test_pvalue(row['p_KPSS_Diff1'], 'KPSS')}: "
                f"{interpret_pvalue(row['p_KPSS_Diff1'], 'KPSS')}"
            )
            st.success(f"Kesimpulan gabungan differencing: **{diff_label}.** {diff_detail}")

            if pd.isna(row["Lambda_BoxCox"]):
                boxcox_note = (
                    "Lambda Box-Cox tidak dihitung karena terdapat nilai nol/negatif "
                    "pada data latih."
                )
            else:
                boxcox_note = (
                    f"Lambda Box-Cox pada data latih = {row['Lambda_BoxCox']:.4f}."
                )
            st.caption(
                boxcox_note + " Box-Cox diperiksa sebagai diagnostik ragam; "
                "sesuai notebook, model tetap diestimasi pada skala asli dan "
                "tidak menerapkan transformasi Box-Cox pada target."
            )

    st.info(
        "Untuk IHSG, hasil ADF dan KPSS pada level mendukung ketidakstasioneran, "
        "sedangkan setelah differencing orde 1 keduanya mendukung stasioneritas. "
        "Variabel eksogen juga diperiksa secara individual; hasilnya tidak boleh "
        "disimpulkan hanya dari uji IHSG."
    )

    diff_ihsg = train["IHSG"].diff().dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(train["Date"].iloc[1:], diff_ihsg, linewidth=0.8)
    axes[0].axhline(0, linestyle="--", linewidth=1)
    axes[0].set_title("IHSG setelah differencing orde 1")
    axes[0].grid(alpha=0.25)
    plot_acf(diff_ihsg, lags=20, ax=axes[1])
    axes[1].set_title("ACF IHSG differencing orde 1")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    plot_pacf(diff_ihsg, lags=20, ax=ax, method="ywm")
    ax.set_title("PACF IHSG differencing orde 1")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ------------------------------- Tab 3 ----------------------------------------
with tabs[2]:
    st.subheader("Perbandingan kandidat ARIMA dan ARIMAX")
    st.write(
        "Sebanyak 13 orde kandidat pada notebook diestimasi untuk ARIMA dan "
        "ARIMAX. AIC/BIC yang lebih rendah menunjukkan trade-off kecocokan "
        "dan kompleksitas yang lebih baik; diagnostik residual dan signifikansi "
        "parameter tetap perlu diperiksa sebelum memilih model."
    )
    arima_candidates, arimax_candidates = fit_candidate_models(train)
    left, right = st.columns(2)
    with left:
        st.markdown("**Kandidat ARIMA**")
        st.dataframe(arima_candidates, use_container_width=True, hide_index=True)
        st.caption(
            "AIC minimum: "
            f"{arima_candidates.loc[arima_candidates.AIC.idxmin(), 'Model']}."
        )
    with right:
        st.markdown("**Kandidat ARIMAX (3 eksogen)**")
        st.dataframe(arimax_candidates, use_container_width=True, hide_index=True)
        st.caption(
            "AIC minimum dalam himpunan 13 kandidat: "
            f"{arimax_candidates.loc[arimax_candidates.AIC.idxmin(), 'Model']}."
        )

    st.markdown("#### Uji signifikansi kandidat teratas dan model akhir")
    model_a, model_x = fit_final_models(train)
    model_a_212 = SARIMAX(train["IHSG"], order=(2, 1, 2)).fit(disp=False)
    model_x_212 = SARIMAX(
        train["IHSG"], exog=train[EXOG], order=(2, 1, 2)
    ).fit(disp=False)
    model_sp = SARIMAX(
        train["IHSG"], exog=train[["SP500_lag1"]], order=ORDE_FINAL
    ).fit(disp=False)

    significance_models = [
        ("ARIMA(2,1,2) — AIC terendah", model_a_212),
        ("ARIMA(5,1,0) — model akhir", model_a),
        ("ARIMAX(2,1,2) — 3 eksogen", model_x_212),
        ("ARIMAX(5,1,0) — 3 eksogen / model akhir", model_x),
        ("ARIMAX(5,1,0) — SP500 saja / parsimoni", model_sp),
    ]
    for label, fitted_model in significance_models:
        with st.expander(label):
            params = parameter_table(fitted_model)
            st.dataframe(params, use_container_width=True, hide_index=True)
            nonsignificant = params.loc[
                params["p_value"] >= 0.05, "Parameter"
            ].tolist()
            if nonsignificant:
                st.warning(
                    "Parameter dengan p-value ≥ 0,05: "
                    + ", ".join(nonsignificant)
                    + ". Koefisien tersebut belum signifikan pada taraf 5%."
                )
            else:
                st.success("Seluruh parameter memiliki p-value < 0,05.")

    st.markdown("#### Perbandingan spesifikasi ARIMAX tiga eksogen dan SP500 saja")
    comparison_sp = pd.DataFrame([
        {
            "Spesifikasi": "ARIMAX(5,1,0) — USDIDR, SP500, VIX",
            "Jumlah parameter": len(model_x.params),
            "AIC": model_x.aic,
            "BIC": model_x.bic,
        },
        {
            "Spesifikasi": "ARIMAX(5,1,0) — SP500 saja",
            "Jumlah parameter": len(model_sp.params),
            "AIC": model_sp.aic,
            "BIC": model_sp.bic,
        },
    ]).round(4)
    st.dataframe(comparison_sp, use_container_width=True, hide_index=True)
    st.warning(
        "Catatan interpretasi: pada notebook, ARIMAX tiga eksogen dipertahankan "
        "sebagai model utama sesuai rancangan penelitian dan himpunan 13 kandidat. "
        "Namun, spesifikasi tambahan SP500 saja menghasilkan AIC/BIC yang lebih "
        "rendah pada data latih. Selain itu, koefisien USDIDR dan VIX pada model "
        "tiga eksogen tidak signifikan pada taraf 5%, sedangkan SP500 signifikan. "
        "Temuan ini perlu dilaporkan sebagai hasil analisis parsimoni/sensitivitas; "
        "jangan menyatakan bahwa tiga eksogen terbukti paling unggul menurut semua kriteria."
    )

    arima_212 = arima_candidates.loc[arima_candidates["Model"] == "ARIMA(2, 1, 2)"].iloc[0]
    arima_510 = arima_candidates.loc[arima_candidates["Model"] == "ARIMA(5, 1, 0)"].iloc[0]
    arimax_510 = arimax_candidates.loc[arimax_candidates["Model"] == "ARIMAX(5, 1, 0)"].iloc[0]
    st.markdown("#### Ringkasan alasan pemilihan model")
    st.info(
        f"ARIMA(2,1,2) memiliki AIC terendah ({arima_212['AIC']:.2f}), "
        f"tetapi Ljung-Box lag 10 menghasilkan p={arima_212['LB_p10']:.4f} "
        f"(<0,05), sehingga masih ada indikasi autokorelasi residual pada lag tersebut. "
        f"ARIMA(5,1,0) memiliki AIC {arima_510['AIC']:.2f} dan lolos Ljung-Box "
        f"pada lag 10 ({arima_510['LB_p10']:.4f}) serta lag 20 "
        f"({arima_510['LB_p20']:.4f}). ARIMAX(5,1,0) memiliki AIC terendah "
        f"di antara 13 kandidat ARIMAX ({arimax_510['AIC']:.2f}) dan lolos "
        f"Ljung-Box pada lag 10 dan 20."
    )
    st.caption(
        "Orde akhir tetap mengikuti notebook penelitian: ARIMA(5,1,0) dan "
        "ARIMAX(5,1,0) tiga eksogen. Hasil spesifikasi SP500 saja ditampilkan "
        "terbuka sebagai temuan tambahan yang perlu dibahas."
    )

# ------------------------------- Tab 4 ----------------------------------------
with tabs[3]:
    st.subheader("Diagnostik residual dan evaluasi data uji")
    model_a, model_x = fit_final_models(train)
    resid_a = model_a.resid.iloc[1:]
    resid_x = model_x.resid.iloc[1:]

    # Evaluasi data uji ditampilkan lebih dahulu agar pembagian 80:20 dan hasil
    # pengujian model terlihat jelas sebelum diagnostik residual.
    st.markdown("#### Evaluasi pada data uji (20%)")
    st.caption(
        f"Data uji: {len(test):,} observasi · "
        f"{test['Date'].min().date()} sampai {test['Date'].max().date()}. "
        "Parameter model diestimasi menggunakan data latih (80%)."
    )
    # Prediksi uji mengikuti pendekatan notebook: parameter dilatih pada train,
    # lalu hasil filter/apply dihitung sepanjang seri final untuk one-step-ahead.
    applied_a = model_a.apply(final["IHSG"])
    pred_a = applied_a.fittedvalues.iloc[n_train:].reset_index(drop=True)
    applied_x = model_x.apply(final["IHSG"], exog=final[EXOG])
    pred_x = applied_x.fittedvalues.iloc[n_train:].reset_index(drop=True)
    actual = test["IHSG"].reset_index(drop=True)

    metrics = evaluation_table(actual, pred_a, pred_x)
    st.markdown("#### Akurasi peramalan data uji (one-step-ahead)")
    st.dataframe(metrics, use_container_width=True, hide_index=True)
    best_row = metrics.loc[metrics["RMSE"].idxmin()]
    row_a = metrics.loc[metrics["Model"] == f"ARIMA{ORDE_FINAL}"].iloc[0]
    row_x = metrics.loc[metrics["Model"] == f"ARIMAX{ORDE_FINAL}"].iloc[0]
    rmse_gain = (row_a["RMSE"] - row_x["RMSE"]) / row_a["RMSE"] * 100
    mape_gain = row_a["MAPE (%)"] - row_x["MAPE (%)"]
    st.success(
        f"Berdasarkan data uji, {best_row['Model']} memiliki RMSE terendah. "
        f"Dibanding ARIMA, ARIMAX menurunkan RMSE sekitar {rmse_gain:.2f}% "
        f"dan MAPE sebesar {mape_gain:.4f} poin persentase. "
        "Keunggulan ini relatif kecil dan hanya berlaku pada periode uji "
        "serta skema one-step-ahead yang digunakan."
    )

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(test["Date"], actual, label="Aktual", color="black", linewidth=1.2)
    ax.plot(test["Date"], pred_a, label="ARIMA(5,1,0)", linestyle="--")
    ax.plot(test["Date"], pred_x, label="ARIMAX(5,1,0)", linestyle=":")
    ax.set_title("IHSG aktual vs prediksi pada data uji")
    ax.set_ylabel("IHSG")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    forecast_test = pd.DataFrame({
        "Tanggal": test["Date"].dt.strftime("%Y-%m-%d"),
        "IHSG_Aktual": actual,
        "Ramalan_ARIMA": pred_a,
        "Galat_ARIMA": actual - pred_a,
        "Ramalan_ARIMAX": pred_x,
        "Galat_ARIMAX": actual - pred_x,
    }).round(4)
    with st.expander("Lihat tabel seluruh prediksi data uji"):
        st.dataframe(forecast_test, use_container_width=True, hide_index=True)



    lb_lags = [6, 10, 15, 20]
    lb_a = acorr_ljungbox(
        resid_a, lags=lb_lags, model_df=ORDE_FINAL[0] + ORDE_FINAL[2],
        return_df=True
    )
    lb_x = acorr_ljungbox(
        resid_x, lags=lb_lags, model_df=ORDE_FINAL[0] + ORDE_FINAL[2],
        return_df=True
    )
    lb_table = pd.DataFrame({
        "Lag": lb_lags,
        "LB_Stat_ARIMA": lb_a["lb_stat"].values,
        "p_value_ARIMA": lb_a["lb_pvalue"].values,
        "LB_Stat_ARIMAX": lb_x["lb_stat"].values,
        "p_value_ARIMAX": lb_x["lb_pvalue"].values,
    }).round(4)
    st.markdown("#### Rata-rata residual")
    mean_resid = pd.DataFrame([
        {"Model": "ARIMA(5,1,0)", "Rata-rata residual": resid_a.mean()},
        {"Model": "ARIMAX(5,1,0)", "Rata-rata residual": resid_x.mean()},
    ]).round(4)
    st.dataframe(mean_resid, use_container_width=True, hide_index=True)
    st.caption(
        "Rata-rata residual yang mendekati nol menunjukkan tidak ada bias rata-rata "
        "yang besar pada residual, tetapi belum cukup untuk menyatakan model memadai."
    )
    st.markdown("#### Uji Ljung-Box")
    st.dataframe(lb_table, use_container_width=True, hide_index=True)
    arima_failed_lags = [
        lag for lag in lb_lags if float(lb_a.loc[lag, "lb_pvalue"]) < 0.05
    ]
    arimax_failed_lags = [
        lag for lag in lb_lags if float(lb_x.loc[lag, "lb_pvalue"]) < 0.05
    ]
    if arima_failed_lags:
        st.warning(
            "ARIMA: terdapat indikasi autokorelasi residual pada lag "
            + ", ".join(map(str, arima_failed_lags))
            + ". Pada data notebook ini, lag 15 perlu diperhatikan meskipun "
              "lag 6, 10, dan 20 tidak menolak H0."
        )
    else:
        st.success(
            "ARIMA: tidak ditemukan bukti autokorelasi residual pada seluruh lag yang diuji."
        )
    if arimax_failed_lags:
        st.warning(
            "ARIMAX: terdapat indikasi autokorelasi residual pada lag "
            + ", ".join(map(str, arimax_failed_lags)) + "."
        )
    else:
        st.success(
            "ARIMAX: tidak ditemukan bukti autokorelasi residual pada seluruh lag yang diuji."
        )

    arch_a = het_arch(resid_a, nlags=5)
    arch_x = het_arch(resid_x, nlags=5)
    arch_table = pd.DataFrame([
        {"Model": "ARIMA(5,1,0)", "ARCH-LM stat": arch_a[0],
         "p-value": arch_a[1], "Kesimpulan": interpret_pvalue(arch_a[1], "ARCH-LM")},
        {"Model": "ARIMAX(5,1,0)", "ARCH-LM stat": arch_x[0],
         "p-value": arch_x[1], "Kesimpulan": interpret_pvalue(arch_x[1], "ARCH-LM")},
    ]).round(4)
    st.markdown("#### Uji ARCH-LM (lag 5)")
    arch_display = arch_table.copy()
    arch_display["p-value"] = arch_display["p-value"].map(
        lambda value: format_test_pvalue(value, "ARCH-LM")
    )
    st.dataframe(arch_display, use_container_width=True, hide_index=True)
    if arch_a[1] < 0.05 and arch_x[1] < 0.05:
        st.warning(
            "Kedua model menunjukkan indikasi efek ARCH (p-value < 0,05). "
            "Dengan demikian, variansi residual belum homogen/konstan. "
            "Ini merupakan keterbatasan yang perlu dilaporkan pada data keuangan; "
            "kelolosan Ljung-Box tidak berarti seluruh asumsi residual terpenuhi."
        )
    elif arch_a[1] < 0.05 or arch_x[1] < 0.05:
        st.warning(
            "Setidaknya satu model menunjukkan indikasi efek ARCH (p-value < 0,05). "
            "Variansi residual model tersebut belum dapat dianggap konstan."
        )
    else:
        st.success("Tidak ditemukan bukti efek ARCH pada kedua model untuk lag yang diuji.")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes[0, 0].plot(resid_a.values, linewidth=0.8)
    axes[0, 0].axhline(0, color="red", linestyle="--")
    axes[0, 0].set_title("Residual ARIMA(5,1,0)")
    plot_acf(resid_a, lags=20, ax=axes[0, 1])
    axes[0, 1].set_title("ACF residual ARIMA")
    axes[1, 0].plot(resid_x.values, linewidth=0.8)
    axes[1, 0].axhline(0, color="red", linestyle="--")
    axes[1, 0].set_title("Residual ARIMAX(5,1,0)")
    plot_acf(resid_x, lags=20, ax=axes[1, 1])
    axes[1, 1].set_title("ACF residual ARIMAX")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------- Tab 5 ----------------------------------------
with tabs[4]:
    st.subheader("Ramalan satu langkah setelah observasi terakhir")

    latest_date = final["Date"].max()
    first_date = final["Date"].min()

    st.markdown("#### Cakupan data dan horizon ramalan")
    c1, c2, c3 = st.columns(3)
    c1.metric("Awal periode data", first_date.strftime("%d %b %Y"))
    c2.metric("Observasi IHSG terakhir", latest_date.strftime("%d %b %Y"))
    c3.metric("Horizon ramalan", "1 langkah")

    st.info(
        f"Peramalan dilakukan menggunakan model ARIMA (5,1,0) dan ARIMAX (5,1,0), "
        f"dengan data historis IHSG yang tersedia pada periode "
        f"{first_date.strftime('%d %B %Y')} hingga {latest_date.strftime('%d %B %Y')}. "
        "Hasil yang ditampilkan merupakan simulasi peramalan satu langkah ke depan "
        "berdasarkan observasi terakhir dalam dataset. Periode ramalan mengikuti "
        "ketersediaan data historis dan bukan merupakan prediksi kondisi pasar secara real-time."
    )
    st.caption(
        "Tanggal observasi terakhir diperbarui secara otomatis mengikuti dataset. "
        "Untuk menyajikan hasil sebagai ramalan kondisi pasar terkini, perbarui dataset "
        "terlebih dahulu hingga periode perdagangan terbaru."
    )

    st.markdown("#### Variabel eksogen untuk langkah berikutnya")
    st.write(
        "Untuk meramalkan observasi IHSG berikutnya, ARIMAX membutuhkan nilai "
        "USDIDR, SP500, dan VIX terakhir yang tersedia sebelum sesi target. "
        "Nilai awal diambil dari kolom asli dataset pada/hingga tanggal IHSG terakhir. "
        "Jangan gunakan kolom lag terakhir dari baris IHSG terakhir karena kolom itu "
        "sudah bergeser satu baris untuk menjelaskan observasi terakhir."
    )

    # Ambil nilai eksogen paling mutakhir yang tersedia hingga tanggal IHSG terakhir.
    # Ini merupakan nilai yang menjadi lag-1 untuk observasi target berikutnya.
    raw_until_last_ihsg = df_raw.loc[df_raw["Date"] <= latest_date].copy()
    exog_defaults = {}
    exog_sources = []
    for raw_col, lag_col in zip(["USDIDR", "SP500", "VIX"], EXOG):
        filled = raw_until_last_ihsg[raw_col].ffill()
        if filled.empty or pd.isna(filled.iloc[-1]):
            st.error(f"Tidak ada nilai {raw_col} yang tersedia hingga {latest_date.date()}.")
            st.stop()
        value = float(filled.iloc[-1])
        last_valid_idx = raw_until_last_ihsg[raw_col].last_valid_index()
        source_date = raw_until_last_ihsg.loc[last_valid_idx, "Date"].date()
        exog_defaults[lag_col] = value
        exog_sources.append({
            "Variabel": lag_col,
            "Nilai input": value,
            "Tanggal observasi sumber": str(source_date),
        })

    st.dataframe(
        pd.DataFrame(exog_sources).round(4),
        use_container_width=True,
        hide_index=True,
    )

    c1, c2, c3 = st.columns(3)
    usd = c1.number_input(
        "USDIDR lag-1 untuk target berikutnya",
        value=exog_defaults["USDIDR_lag1"],
        format="%.4f",
        key="forecast_usdidr",
    )
    sp = c2.number_input(
        "SP500 lag-1 untuk target berikutnya",
        value=exog_defaults["SP500_lag1"],
        format="%.4f",
        key="forecast_sp500",
    )
    vix = c3.number_input(
        "VIX lag-1 untuk target berikutnya",
        value=exog_defaults["VIX_lag1"],
        format="%.4f",
        key="forecast_vix",
    )

    st.caption(
        "Nilai input dapat diubah jika tersedia informasi eksogen yang lebih baru. "
        "Tanggal target tidak ditampilkan sebagai tanggal kalender pasti karena "
        "dataset tidak menyertakan kalender libur/perdagangan BEI setelah observasi terakhir."
    )
    st.caption(
        "Catatan: pada estimasi data latih, koefisien USDIDR dan VIX pada spesifikasi "
        "ARIMAX tiga eksogen tidak signifikan pada taraf 5%. Nilai input tetap "
        "disediakan sesuai spesifikasi model penelitian; interpretasikan kontribusinya "
        "dengan hati-hati."
    )

    if st.button("Hitung ramalan satu langkah", type="primary"):
        with st.spinner("Mengestimasi ulang model menggunakan seluruh data yang tersedia..."):
            # Setelah evaluasi selesai, model diestimasi ulang pada seluruh observasi
            # untuk menghasilkan ramalan setelah titik data terakhir.
            # Gunakan default SARIMAX yang sama dengan notebook penelitian.
            full_a = SARIMAX(
                final["IHSG"], order=ORDE_FINAL
            ).fit(disp=False)
            full_x = SARIMAX(
                final["IHSG"], exog=final[EXOG], order=ORDE_FINAL
            ).fit(disp=False)

            exog_next = pd.DataFrame(
                [[usd, sp, vix]], columns=EXOG
            )
            pred_next_a = full_a.get_forecast(steps=1)
            pred_next_x = full_x.get_forecast(steps=1, exog=exog_next)

        a_mean = float(pred_next_a.predicted_mean.iloc[0])
        x_mean = float(pred_next_x.predicted_mean.iloc[0])
        a_ci = pred_next_a.conf_int().iloc[0]
        x_ci = pred_next_x.conf_int().iloc[0]
        abs_diff = abs(a_mean - x_mean)
        pct_diff = abs_diff / abs(a_mean) * 100 if a_mean else np.nan

        st.markdown("#### Hasil ramalan")
        m1, m2, m3 = st.columns(3)
        m1.metric("ARIMA (5,1,0)", f"{a_mean:,.2f}")
        m2.metric("ARIMAX (5,1,0)", f"{x_mean:,.2f}")
        m3.metric("Selisih absolut", f"{abs_diff:,.2f}")
        if x_mean < a_mean:
            m3.caption(f"ARIMAX {pct_diff:.4f}% lebih rendah dari ARIMA")
        elif x_mean > a_mean:
            m3.caption(f"ARIMAX {pct_diff:.4f}% lebih tinggi dari ARIMA")
        else:
            m3.caption("Kedua hasil ramalan sama.")

        forecast_compare = pd.DataFrame([
            {
                "Model": "ARIMA(5,1,0)",
                "Ramalan": a_mean,
                "Batas bawah 95%": float(a_ci.iloc[0]),
                "Batas atas 95%": float(a_ci.iloc[1]),
            },
            {
                "Model": "ARIMAX(5,1,0)",
                "Ramalan": x_mean,
                "Batas bawah 95%": float(x_ci.iloc[0]),
                "Batas atas 95%": float(x_ci.iloc[1]),
            },
        ]).round(4)
        st.dataframe(forecast_compare, use_container_width=True, hide_index=True)

        if pct_diff < 0.1:
            st.info(
                "Kedua prediksi sangat berdekatan untuk input eksogen saat ini. "
                "Ini bukan otomatis kesalahan aplikasi: kontribusi input eksogen "
                "pada titik ramalan ini relatif kecil terhadap nilai prediksi ARIMA. "
                "Perbedaan model tetap perlu dinilai dari metrik data uji, bukan dari "
                "seberapa jauh dua angka ramalan satu langkah terlihat berbeda."
            )
        else:
            st.info(
                "Kedua model menghasilkan nilai yang berbeda. Perbedaan ini muncul "
                "karena ARIMAX juga menggunakan tiga input eksogen lag-1. "
                "Periksa kembali nilai dan tanggal sumber input sebelum menafsirkan hasil."
            )

        st.caption(
            "Interval 95% adalah interval prediksi model, bukan jaminan rentang nilai aktual. "
            "Ramalan ini merupakan satu langkah setelah data terakhir dan tidak boleh "
            "disebut ramalan untuk tanggal tertentu sebelum tanggal sesi BEI diverifikasi."
        )

# ------------------------------ Export ----------------------------------------
st.divider()
st.subheader("Unduh tabel hasil penelitian")
if st.button("Siapkan workbook Excel", key="prepare_excel"):
    with st.spinner("Menyiapkan seluruh tabel hasil..."):
        st_table = stationarity_table(train)
        candidates_a, candidates_x = fit_candidate_models(train)
        model_a, model_x = fit_final_models(train)
        model_a_212 = SARIMAX(train["IHSG"], order=(2, 1, 2)).fit(disp=False)
        model_x_212 = SARIMAX(train["IHSG"], exog=train[EXOG], order=(2, 1, 2)).fit(disp=False)
        model_sp = SARIMAX(train["IHSG"], exog=train[["SP500_lag1"]], order=ORDE_FINAL).fit(disp=False)
        resid_a, resid_x = model_a.resid.iloc[1:], model_x.resid.iloc[1:]
        lb_a = acorr_ljungbox(
            resid_a, lags=[6, 10, 15, 20],
            model_df=ORDE_FINAL[0] + ORDE_FINAL[2], return_df=True
        ).reset_index()
        lb_x = acorr_ljungbox(
            resid_x, lags=[6, 10, 15, 20],
            model_df=ORDE_FINAL[0] + ORDE_FINAL[2], return_df=True
        ).reset_index()
        lb_export = pd.DataFrame({
            "Lag": lb_a["index"],
            "LB_Stat_ARIMA": lb_a["lb_stat"],
            "p_value_ARIMA": lb_a["lb_pvalue"],
            "LB_Stat_ARIMAX": lb_x["lb_stat"],
            "p_value_ARIMAX": lb_x["lb_pvalue"],
        }).round(4)
        pred_a = model_a.apply(final["IHSG"]).fittedvalues.iloc[n_train:].reset_index(drop=True)
        pred_x = model_x.apply(final["IHSG"], exog=final[EXOG]).fittedvalues.iloc[n_train:].reset_index(drop=True)
        actual = test["IHSG"].reset_index(drop=True)
        metrics = evaluation_table(actual, pred_a, pred_x)
        forecast_test = pd.DataFrame({
            "Tanggal": test["Date"].dt.strftime("%Y-%m-%d"),
            "IHSG_Aktual": actual,
            "Ramalan_ARIMA": pred_a,
            "Galat_ARIMA": actual - pred_a,
            "Ramalan_ARIMAX": pred_x,
            "Galat_ARIMAX": actual - pred_x,
        }).round(4)
        arch_a = het_arch(resid_a, nlags=5)
        arch_x = het_arch(resid_x, nlags=5)
        arch_export = pd.DataFrame([
            {"Model": "ARIMA(5,1,0)", "ARCH_LM_stat": arch_a[0], "p_value": arch_a[1]},
            {"Model": "ARIMAX(5,1,0)", "ARCH_LM_stat": arch_x[0], "p_value": arch_x[1]},
        ]).round(4)
        residual_export = pd.DataFrame([
            {"Model": "ARIMA(5,1,0)", "Rata_rata_residual": resid_a.mean()},
            {"Model": "ARIMAX(5,1,0)", "Rata_rata_residual": resid_x.mean()},
        ]).round(4)
        significance_compare = pd.DataFrame([
            {"Model": label, "Parameter": row["Parameter"],
             "Koefisien": row["Koefisien"], "Std_Error": row["Std_Error"],
             "z_stat": row["z_stat"], "p_value": row["p_value"]}
            for label, fitted in [
                ("ARIMA(2,1,2)", model_a_212), ("ARIMA(5,1,0)", model_a),
                ("ARIMAX(2,1,2)_3exog", model_x_212),
                ("ARIMAX(5,1,0)_3exog", model_x),
                ("ARIMAX(5,1,0)_SP500_only", model_sp),
            ]
            for _, row in parameter_table(fitted).iterrows()
        ]).round(4)
        corr = final[VARIABEL_FINAL].corr().reset_index(names="Variabel")
        desc = final[VARIABEL_FINAL].describe().T
        desc["median"] = final[VARIABEL_FINAL].median()
        desc = desc.reset_index(names="Variabel")
        sheets = {
            "1_Deskriptif": desc.round(4),
            "2_Korelasi": corr.round(4),
            "3_Stasioneritas": st_table,
            "4_Kandidat_ARIMA": candidates_a,
            "5_Kandidat_ARIMAX": candidates_x,
            "6_Param_ARIMA": parameter_table(model_a),
            "7_Param_ARIMAX": parameter_table(model_x),
            "8_Evaluasi_Metrik": metrics,
            "9_Ramalan_Data_Uji": forecast_test,
            "10_LjungBox": lb_export,
            "11_ARCH_LM": arch_export,
            "12_Rata_Rata_Residual": residual_export,
            "13_Signifikansi_Kandidat": significance_compare,
            "14_Audit_Kualitas_Data": data_quality,
        }
        excel_bytes = make_excel(sheets)
    st.download_button(
        "⬇️ Download hasil_penelitian_arima_arimax.xlsx",
        data=excel_bytes,
        file_name="hasil_penelitian_arima_arimax.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
