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


@st.cache_data(show_spinner=False)
def load_and_prepare(file_bytes: bytes):
    df = pd.read_csv(io.BytesIO(file_bytes))
    required = ["Date"] + VARIABEL_AWAL
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    n_awal = len(df)

    # Persis mengikuti notebook: forward-fill pada kalender penuh, baru shift(1).
    for col in ["USDIDR", "SP500", "VIX"]:
        df[f"{col}_lag1"] = df[col].ffill().shift(1)

    df_kalender = df[df["IHSG"].notna()].reset_index(drop=True)
    n_kalender = len(df_kalender)
    final = (
        df_kalender[["Date"] + VARIABEL_FINAL]
        .dropna()
        .reset_index(drop=True)
    )
    return df, df_kalender, final, n_awal, n_kalender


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

st.title("📈 Peramalan IHSG: ARIMA vs ARIMAX")
st.caption(
    "Implementasi notebook terbaru: kalender IHSG, variabel eksogen lag 1, "
    "dan model akhir ARIMA/ARIMAX (5,1,0)."
)

if file_bytes is None:
    st.info("Upload `dataset_ihsg_eksogen.csv` melalui sidebar untuk memulai.")
    st.stop()

try:
    df_raw, df_calendar, final, n_awal, n_kalender = load_and_prepare(file_bytes)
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
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baris awal", f"{n_awal:,}")
    c2.metric("Hari perdagangan IHSG", f"{n_kalender:,}")
    c3.metric("Siap analisis", f"{len(final):,}")
    c4.metric("Latih / Uji", f"{len(train):,} / {len(test):,}")
    st.caption(
        f"Latih: {train.Date.min().date()} – {train.Date.max().date()} · "
        f"Uji: {test.Date.min().date()} – {test.Date.max().date()}"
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
    st.dataframe(st_table, use_container_width=True, hide_index=True)
    st.caption(
        "ADF: H0 mengandung akar unit. KPSS: H0 stasioner. "
        "Keputusan dibaca bersama karena hipotesis nol kedua uji berbeda."
    )
    for _, row in st_table.iterrows():
        with st.expander(f"Interpretasi {row['Variabel']}"):
            st.write(
                f"Pada level, ADF p-value = {row['p_ADF_Level']:.4f}: "
                f"{interpret_pvalue(row['p_ADF_Level'], 'ADF')} "
                f"KPSS p-value = {row['p_KPSS_Level']:.4f}: "
                f"{interpret_pvalue(row['p_KPSS_Level'], 'KPSS')}"
            )
            st.write(
                f"Setelah differencing orde 1, ADF p-value = "
                f"{row['p_ADF_Diff1']:.4f}: "
                f"{interpret_pvalue(row['p_ADF_Diff1'], 'ADF')} "
                f"KPSS p-value = {row['p_KPSS_Diff1']:.4f}: "
                f"{interpret_pvalue(row['p_KPSS_Diff1'], 'KPSS')}"
            )
            st.write(
                f"Lambda Box-Cox pada data latih: {row['Lambda_BoxCox']:.4f}. "
                "Lambda ini disajikan sebagai informasi transformasi; "
                "model pada notebook tetap diestimasi pada skala IHSG asli."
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
        "dan kompleksitas yang lebih baik; diagnostik residual tetap perlu "
        "diperiksa sebelum memilih model."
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
        st.markdown("**Kandidat ARIMAX**")
        st.dataframe(arimax_candidates, use_container_width=True, hide_index=True)
        st.caption(
            "AIC minimum: "
            f"{arimax_candidates.loc[arimax_candidates.AIC.idxmin(), 'Model']}."
        )

    st.markdown("#### Pemeriksaan signifikansi model akhir")
    model_a, model_x = fit_final_models(train)
    params_a = parameter_table(model_a)
    params_x = parameter_table(model_x)
    p1, p2 = st.columns(2)
    with p1:
        st.markdown("**ARIMA(5,1,0)**")
        st.dataframe(params_a, use_container_width=True, hide_index=True)
    with p2:
        st.markdown("**ARIMAX(5,1,0)**")
        st.dataframe(params_x, use_container_width=True, hide_index=True)

    st.markdown("#### Variasi parsimoni ARIMAX dengan SP500_lag1")
    st.write(
        "Notebook juga memeriksa spesifikasi ARIMAX(5,1,0) dengan "
        "SP500_lag1 saja. Variasi ini ditampilkan sebagai analisis tambahan, "
        "bukan menggantikan model utama tiga variabel eksogen."
    )
    model_sp = SARIMAX(
        train["IHSG"], exog=train[["SP500_lag1"]], order=ORDE_FINAL
    ).fit(disp=False)
    st.dataframe(parameter_table(model_sp), use_container_width=True, hide_index=True)

    st.info(
        "Orde akhir pada notebook ditetapkan ARIMA(5,1,0) dan ARIMAX(5,1,0). "
        "Tabel kandidat dan signifikansi ditampilkan agar alasan pemilihan "
        "dapat ditinjau, bukan hanya berdasarkan satu angka AIC."
    )

# ------------------------------- Tab 4 ----------------------------------------
with tabs[3]:
    st.subheader("Diagnostik residual dan evaluasi data uji")
    model_a, model_x = fit_final_models(train)
    resid_a = model_a.resid.iloc[1:]
    resid_x = model_x.resid.iloc[1:]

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
    st.markdown("#### Uji Ljung-Box")
    st.dataframe(lb_table, use_container_width=True, hide_index=True)
    st.write(
        "Interpretasi pada lag 20 — ARIMA: "
        + interpret_pvalue(float(lb_a.loc[20, "lb_pvalue"]), "Ljung-Box")
    )
    st.write(
        "Interpretasi pada lag 20 — ARIMAX: "
        + interpret_pvalue(float(lb_x.loc[20, "lb_pvalue"]), "Ljung-Box")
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
    st.dataframe(arch_table, use_container_width=True, hide_index=True)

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
    st.success(
        f"Berdasarkan RMSE pada data uji, nilai lebih rendah diperoleh "
        f"oleh {best_row['Model']} (RMSE {best_row['RMSE']:.4f}). "
        "Kesimpulan ini terbatas pada periode uji dan skema one-step-ahead."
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

# ------------------------------- Tab 5 ----------------------------------------
with tabs[4]:
    st.subheader("Ramalan satu sesi perdagangan berikutnya")
    st.warning(
        "Notebook terbaru menguji prediksi one-step-ahead pada periode uji, "
        "bukan menetapkan nilai eksogen untuk tanggal setelah data terakhir. "
        "Karena ARIMAX membutuhkan variabel eksogen, jangan menganggap nilai "
        "terakhir otomatis sebagai nilai yang benar untuk sesi berikutnya."
    )
    st.markdown("#### Input variabel eksogen lag 1")
    st.write(
        "Masukkan nilai USDIDR, SP500, dan VIX yang tersedia sebelum sesi IHSG "
        "yang ingin diramalkan. Nilai ini menjadi input lag 1 untuk ARIMAX."
    )
    latest_date = final["Date"].max()
    next_date = st.date_input(
        "Tanggal sesi IHSG yang ingin diramalkan",
        value=(latest_date + pd.offsets.BDay(1)).date()
    )
    last_exog = final.iloc[-1][EXOG]
    c1, c2, c3 = st.columns(3)
    usd = c1.number_input("USDIDR_lag1", value=float(last_exog["USDIDR_lag1"]), format="%.4f")
    sp = c2.number_input("SP500_lag1", value=float(last_exog["SP500_lag1"]), format="%.4f")
    vix = c3.number_input("VIX_lag1", value=float(last_exog["VIX_lag1"]), format="%.4f")
    st.caption(
        f"Data IHSG terakhir: {latest_date.date()}. Nilai awal input berasal "
        "dari baris lag terakhir yang tersedia dan harus diverifikasi/diperbarui "
        "oleh pengguna sebelum digunakan."
    )
    if st.button("Hitung ramalan sesi berikutnya", type="primary"):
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
        m1, m2 = st.columns(2)
        m1.metric("Ramalan ARIMA(5,1,0)", f"{a_mean:,.2f}")
        m2.metric("Ramalan ARIMAX(5,1,0)", f"{x_mean:,.2f}")
        forecast_compare = pd.DataFrame([
            {"Model": "ARIMA(5,1,0)", "Ramalan": a_mean,
             "Batas bawah 95%": float(a_ci.iloc[0]), "Batas atas 95%": float(a_ci.iloc[1])},
            {"Model": "ARIMAX(5,1,0)", "Ramalan": x_mean,
             "Batas bawah 95%": float(x_ci.iloc[0]), "Batas atas 95%": float(x_ci.iloc[1])},
        ]).round(4)
        st.dataframe(forecast_compare, use_container_width=True, hide_index=True)
        st.caption(
            f"Target tanggal: {next_date}. Interval merupakan interval prediksi "
            "model 95%, bukan jaminan rentang nilai aktual."
        )
        st.info(
            "Ramalan ARIMAX bergantung pada tiga input eksogen lag 1. "
            "Jika nilai input tidak mencerminkan informasi yang tersedia sebelum "
            "sesi target, hasil ARIMAX tidak dapat ditafsirkan sebagai ramalan "
            "operasional yang valid."
        )

# ------------------------------ Export ----------------------------------------
st.divider()
st.subheader("Unduh tabel hasil penelitian")
if st.button("Siapkan workbook Excel", key="prepare_excel"):
    with st.spinner("Menyiapkan seluruh tabel hasil..."):
        st_table = stationarity_table(train)
        candidates_a, candidates_x = fit_candidate_models(train)
        model_a, model_x = fit_final_models(train)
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
        }
        excel_bytes = make_excel(sheets)
    st.download_button(
        "⬇️ Download hasil_penelitian_arima_arimax.xlsx",
        data=excel_bytes,
        file_name="hasil_penelitian_arima_arimax.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
