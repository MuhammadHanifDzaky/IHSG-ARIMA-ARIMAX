import os
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# -----------------------------------------------------------------------------
# Konfigurasi Halaman
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Dashboard Peramalan IHSG — ARIMA vs ARIMAX",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Styling profesional dengan kontras tinggi dan garis tegas
st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 4px solid #1E3A8A;
        border-radius: 6px;
        padding: 12px 16px;
    }
    [data-testid="stMetricLabel"] {
        color: #334155 !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"] {
        color: #0F172A !important;
        font-weight: 700 !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 2px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        color: #475569;
    }
    .stTabs [aria-selected="true"] {
        color: #1E3A8A !important;
        border-bottom-color: #1E3A8A !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Palet warna konsisten & tajam (Institutional Financial Palette)
COLOR_ACTUAL = "#0F172A"   # Deep Charcoal-Navy
COLOR_ARIMAX = "#B91C1C"   # Deep Crimson (Model Terbaik)
COLOR_ARIMA = "#1D4ED8"    # Crisp Royal Blue (Baseline)
COLOR_HIST = "#1E3A8A"     # Institutional Navy

EXCEL_PATH = "hasil_penelitian_arima_arimax.xlsx"
CSV_PATH = "dataset_ihsg_eksogen.csv"


# -----------------------------------------------------------------------------
# Fungsi Pemuatan Data (dengan Caching)
# -----------------------------------------------------------------------------
@st.cache_data
def load_excel_results(path: str) -> dict:
    sheets = [
        "1_Deskriptif",
        "2_Korelasi",
        "3_Stasioneritas",
        "4_Kandidat_AIC_BIC",
        "5_Param_ARIMA",
        "6_Param_ARIMAX",
        "7_Uji_LjungBox",
        "8_Evaluasi_Metrik",
        "9_Ramalan_Data_Uji",
    ]
    data = {}
    for s in sheets:
        if s in ("1_Deskriptif", "2_Korelasi"):
            data[s] = pd.read_excel(path, sheet_name=s, index_col=0)
        else:
            data[s] = pd.read_excel(path, sheet_name=s)
    data["9_Ramalan_Data_Uji"]["Tanggal"] = pd.to_datetime(
        data["9_Ramalan_Data_Uji"]["Tanggal"]
    )
    return data


@st.cache_data
def load_aligned_series(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    for col in ["USDIDR", "SP500", "VIX"]:
        df[f"{col}_lag1"] = df[col].ffill().shift(1)
    df_final = (
        df[df["IHSG"].notna()][
            ["Date", "IHSG", "USDIDR_lag1", "SP500_lag1", "VIX_lag1"]
        ]
        .dropna()
        .reset_index(drop=True)
    )
    return df_final


if not os.path.exists(EXCEL_PATH) or not os.path.exists(CSV_PATH):
    st.error(
        "Berkas data (`hasil_penelitian_arima_arimax.xlsx` atau `dataset_ihsg_eksogen.csv`) "
        "tidak ditemukan di direktori kerja."
    )
    st.stop()

res = load_excel_results(EXCEL_PATH)
df_aligned = load_aligned_series(CSV_PATH)

df_eval = res["8_Evaluasi_Metrik"]
df_fc = res["9_Ramalan_Data_Uji"]
df_param_arimax = res["6_Param_ARIMAX"]
df_param_arima = res["5_Param_ARIMA"]
df_kandidat = res["4_Kandidat_AIC_BIC"]
df_lb = res["7_Uji_LjungBox"]
df_stat = res["3_Stasioneritas"]
df_desc = res["1_Deskriptif"]

# Ambil metrik utama
row_arima = df_eval[df_eval["Model"].str.startswith("ARIMA(")].iloc[0]
row_arimax = df_eval[df_eval["Model"].str.startswith("ARIMAX(")].iloc[0]
mse_drop_pct = ((row_arima["MSE"] - row_arimax["MSE"]) / row_arima["MSE"]) * 100

# -----------------------------------------------------------------------------
# Sidebar (Kontrol Pengguna)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Pengaturan Tampilan")
    min_date = df_fc["Tanggal"].min().date()
    max_date = df_fc["Tanggal"].max().date()
    date_range = st.date_input(
        "Rentang Tanggal Periode Uji",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    show_arima_line = st.checkbox("Tampilkan garis pembanding ARIMA", value=True)
    st.divider()
    st.markdown(
        "**Tentang Proyek**\n\n"
        "Perbandingan model peramalan **ARIMA** dan **ARIMAX** pada IHSG "
        "menggunakan informasi sesi global sebelumnya (`S&P 500`, `USD/IDR`, dan `VIX`).\n\n"
        "- **Data Latih:** 1.315 hari (80%)\n"
        "- **Data Uji:** 329 hari (20%)\n"
        "- **Skema:** *One-step-ahead* (bebas *look-ahead bias*)"
    )

# Filter tanggal uji
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_d, end_d = df_fc["Tanggal"].min(), df_fc["Tanggal"].max()

df_fc_filt = df_fc[(df_fc["Tanggal"] >= start_d) & (df_fc["Tanggal"] <= end_d)].copy()

# -----------------------------------------------------------------------------
# Header Utama
# -----------------------------------------------------------------------------
st.title("📈 Dashboard Peramalan IHSG: ARIMA vs ARIMAX")
st.caption(
    "Ringkasan interaktif hasil penelitian peramalan Indeks Harga Saham Gabungan (IHSG) "
    "dengan variabel penggerak global (S&P 500, USD/IDR, dan VIX)."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Ringkasan Eksekutif",
        "2. Data & Penggerak Global",
        "3. Performa & Hasil Ramalan",
        "4. Detail Metodologi",
    ]
)

# =============================================================================
# TAB 1: RINGKASAN EKSEKUTIF
# =============================================================================
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        label="Model Terbaik",
        value=str(row_arimax["Model"]),
        delta="Lolos White Noise",
    )
    c2.metric(
        label="Akurasi Rata-rata (MAPE)",
        value=f"{row_arimax['MAPE (%)']:.2f}%",
        delta=f"{row_arimax['MAPE (%)'] - row_arima['MAPE (%)']:.4f}% vs ARIMA",
        delta_color="inverse",
    )
    c3.metric(
        label="Simpangan Rata-rata (RMSE)",
        value=f"{row_arimax['RMSE']:.2f} poin",
        delta=f"{row_arimax['RMSE'] - row_arima['RMSE']:.2f} poin vs ARIMA",
        delta_color="inverse",
    )
    c4.metric(
        label="Penurunan Error (MSE)",
        value=f"-{mse_drop_pct:.2f}%",
        delta="Lebih akurat dari ARIMA",
    )

    st.success(
        f"**Kesimpulan Utama:** Penambahan variabel global (terutama **S&P 500** sesi AS sebelumnya) "
        f"pada model **{row_arimax['Model']}** menghasilkan ramalan yang lebih akurat dibandingkan "
        f"**{row_arima['Model']}** dengan kesalahan rata-rata hanya **{row_arimax['MAPE (%)']:.2f}%** "
        f"selama periode uji."
    )

    st.subheader("Perbandingan IHSG Aktual vs Ramalan pada Periode Uji")
    cols_plot = ["Tanggal", "IHSG_Aktual", "Ramalan_ARIMAX"]
    if show_arima_line:
        cols_plot.append("Ramalan_ARIMA")

    df_melt = df_fc_filt[cols_plot].melt(
        id_vars="Tanggal", var_name="Seri", value_name="Nilai_IHSG"
    )
    label_map = {
        "IHSG_Aktual": "IHSG Aktual",
        "Ramalan_ARIMAX": f"Ramalan {row_arimax['Model']}",
        "Ramalan_ARIMA": f"Ramalan {row_arima['Model']}",
    }
    df_melt["Seri"] = df_melt["Seri"].map(label_map)

    chart_fc = (
        alt.Chart(df_melt)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("Tanggal:T", title="Tanggal Perdagangan"),
            y=alt.Y(
                "Nilai_IHSG:Q",
                title="Indeks IHSG",
                scale=alt.Scale(zero=False),
            ),
            color=alt.Color(
                "Seri:N",
                scale=alt.Scale(
                    domain=[
                        "IHSG Aktual",
                        f"Ramalan {row_arimax['Model']}",
                        f"Ramalan {row_arima['Model']}",
                    ],
                    range=[COLOR_ACTUAL, COLOR_ARIMAX, COLOR_ARIMA],
                ),
            ),
            strokeDash=alt.condition(
                alt.datum.Seri == "IHSG Aktual",
                alt.value([0]),
                alt.value([5, 3]),
            ),
            tooltip=[
                alt.Tooltip("Tanggal:T", title="Tanggal"),
                alt.Tooltip("Seri:N", title="Keterangan"),
                alt.Tooltip("Nilai_IHSG:Q", title="IHSG", format=",.2f"),
            ],
        )
        .properties(height=400)
        .interactive()
    )
    st.altair_chart(chart_fc, use_container_width=True)

    # Simulasi What-If Sederhana untuk POV Pengguna
    st.subheader("Simulasi Skenario Pengaruh Global (*What-If*)")
    st.caption(
        "Uji perkiraan dampak perubahan variabel global semalam terhadap perubahan IHSG "
        "berdasarkan koefisien eksogen model ARIMAX(5, 1, 0)."
    )

    coef_map = dict(zip(df_param_arimax["Parameter"], df_param_arimax["Koefisien"]))
    b_sp = float(coef_map.get("SP500_lag1", 0.0))
    b_usd = float(coef_map.get("USDIDR_lag1", 0.0))
    b_vix = float(coef_map.get("VIX_lag1", 0.0))

    last_row = df_aligned.iloc[-1]
    sc1, sc2, sc3, sc4 = st.columns(4)
    d_sp = sc1.number_input("Perubahan S&P 500 (poin)", value=25.0, step=5.0)
    d_usd = sc2.number_input("Perubahan USD/IDR (Rp)", value=0.0, step=25.0)
    d_vix = sc3.number_input("Perubahan VIX (poin)", value=0.0, step=0.5)

    est_delta_ihsg = (b_sp * d_sp) + (b_usd * d_usd) + (b_vix * d_vix)
    est_ihsg = float(last_row["IHSG"]) + est_delta_ihsg
    sc4.metric(
        label="Estimasi Dampak ke IHSG",
        value=f"{est_ihsg:,.2f}",
        delta=f"{est_delta_ihsg:+.2f} poin dari penutupan terakhir ({last_row['IHSG']:,.2f})",
    )


# =============================================================================
# TAB 2: DATA & PENGGERAK GLOBAL
# =============================================================================
with tab2:
    st.subheader("Ringkasan Statistik Data Selaras (2020 – 2026)")
    st.caption(
        f"Total **{len(df_aligned):,}** hari perdagangan IHSG yang telah diselaraskan dengan sesi global sebelumnya."
    )

    k1, k2, k3, k4 = st.columns(4)
    for col_box, var_name, label, fmt in [
        (k1, "IHSG", "IHSG (Target)", "{:,.2f}"),
        (k2, "SP500_lag1", "S&P 500 (t-1)", "{:,.2f}"),
        (k3, "USDIDR_lag1", "USD/IDR (t-1)", "Rp {:,.0f}"),
        (k4, "VIX_lag1", "VIX (t-1)", "{:,.2f}"),
    ]:
        r = df_desc.loc[var_name]
        col_box.metric(
            label=label,
            value=fmt.format(r["mean"]),
            delta=f"Min {fmt.format(r['min'])} | Max {fmt.format(r['max'])}",
            delta_color="off",
        )

    with st.expander("Lihat Tabel Statistik Deskriptif Lengkap"):
        st.dataframe(df_desc, use_container_width=True)

    st.subheader("Pergerakan Historis Variabel")
    var_pilihan = st.selectbox(
        "Pilih variabel untuk ditampilkan:",
        options=["IHSG", "SP500_lag1", "USDIDR_lag1", "VIX_lag1"],
        format_func=lambda x: {
            "IHSG": "IHSG (Indeks Harga Saham Gabungan)",
            "SP500_lag1": "S&P 500 (Sesi Sebelumnya)",
            "USDIDR_lag1": "Kurs USD/IDR (Sesi Sebelumnya)",
            "VIX_lag1": "Indeks Volatilitas VIX (Sesi Sebelumnya)",
        }[x],
    )
    chart_hist = (
        alt.Chart(df_aligned)
        .mark_line(color=COLOR_HIST, strokeWidth=1.8)
        .encode(
            x=alt.X("Date:T", title="Tanggal"),
            y=alt.Y(f"{var_pilihan}:Q", title=var_pilihan, scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("Date:T", title="Tanggal"),
                alt.Tooltip(f"{var_pilihan}:Q", title=var_pilihan, format=",.2f"),
            ],
        )
        .properties(height=320)
        .interactive()
    )
    st.altair_chart(chart_hist, use_container_width=True)

    st.subheader("Hubungan Perubahan Harian Antarvariabel")
    col_corr, col_insight = st.columns([1.2, 1])

    with col_corr:
        corr_diff = (
            df_aligned[["IHSG", "USDIDR_lag1", "SP500_lag1", "VIX_lag1"]]
            .diff()
            .dropna()
            .corr()
            .round(4)
        )
        corr_long = corr_diff.reset_index().melt(
            id_vars="index", var_name="Var2", value_name="Korelasi"
        )
        heatmap = (
            alt.Chart(corr_long)
            .mark_rect()
            .encode(
                x=alt.X("index:N", title=""),
                y=alt.Y("Var2:N", title=""),
                color=alt.Color(
                    "Korelasi:Q",
                    scale=alt.Scale(
                        domain=[-1, 0, 1],
                        range=["#B91C1C", "#F8FAFC", "#1D4ED8"],
                    ),
                ),
                tooltip=["index", "Var2", alt.Tooltip("Korelasi:Q", format=".4f")],
            )
            .properties(height=300)
        )
        text_hm = heatmap.mark_text(baseline="middle").encode(
            text=alt.Text("Korelasi:Q", format=".2f"),
            color=alt.condition(
                (alt.datum.Korelasi > 0.45) | (alt.datum.Korelasi < -0.45),
                alt.value("#FFFFFF"),
                alt.value("#0F172A"),
            ),
        )
        st.altair_chart(heatmap + text_hm, use_container_width=True)

    with col_insight:
        st.info(
            "**Temuan Utama Penggerak IHSG:**\n\n"
            "1. **S&P 500 (t-1)** merupakan penggerak global yang **signifikan** "
            f"(koefisien `+{b_sp:.4f}`, *p-value* `0.0000`). Penguatan pasar AS cenderung diikuti penguatan IHSG.\n"
            f"2. **USD/IDR (t-1)** (`{b_usd:.4f}`, *p* `0.5182`) dan **VIX (t-1)** (`{b_vix:.4f}`, *p* `0.3748`) "
            "berarah negatif sesuai teori ekonomi, tetapi pengaruh langsungnya tidak signifikan secara individu "
            "karena sentimen risiko global sudah banyak tercermin pada S&P 500."
        )


# =============================================================================
# TAB 3: PERFORMA & HASIL RAMALAN
# =============================================================================
with tab3:
    st.subheader("Perbandingan Metrik Evaluasi pada Data Uji (329 Hari)")
    st.dataframe(df_eval, use_container_width=True, hide_index=True)

    m_col1, m_col2, m_col3 = st.columns(3)
    for col_m, metric_name in [
        (m_col1, "MSE"),
        (m_col2, "RMSE"),
        (m_col3, "MAPE (%)"),
    ]:
        bar = (
            alt.Chart(df_eval)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Model:N", title=""),
                y=alt.Y(f"{metric_name}:Q", title=metric_name, scale=alt.Scale(zero=False)),
                color=alt.Color(
                    "Model:N",
                    legend=None,
                    scale=alt.Scale(range=[COLOR_ARIMA, COLOR_ARIMAX]),
                ),
                tooltip=["Model", alt.Tooltip(f"{metric_name}:Q", format=",.4f")],
            )
            .properties(height=240, title=f"Perbandingan {metric_name}")
        )
        col_m.altair_chart(bar, use_container_width=True)

    st.subheader("Pemeriksaan Kelayakan Model (Ringkas)")
    h1, h2, h3, h4 = st.columns(4)
    h1.success("**Kestabilan Data**\n\nStasioner pada *differencing* orde 1 ($d = 1$).")
    h2.success("**Bebas Bias**\n\nRata-rata galat mendekati nol (`-0.38` pada ARIMAX).")
    h3.success("**White Noise**\n\nARIMAX lolos Ljung-Box lag 10 ($p = 0.1602 > 0.05$).")
    h4.warning("**Catatan Volatilitas**\n\nEfek ARCH terdeteksi ($p = 0.0000$), error membesar saat pasar bergejolak.")

    st.subheader("Tabel Riwayat Ramalan vs Aktual (Data Uji)")
    df_display = df_fc_filt.copy()
    df_display["Tanggal"] = df_display["Tanggal"].dt.strftime("%Y-%m-%d")
    st.dataframe(df_display, use_container_width=True, hide_index=True)

    csv_bytes = df_display.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Unduh Tabel Ramalan (CSV)",
        data=csv_bytes,
        file_name="ramalan_ihsg_arima_arimax.csv",
        mime="text/csv",
    )


# =============================================================================
# TAB 4: DETAIL METODOLOGI (OPSIONAL / TRANSPARANSI)
# =============================================================================
with tab4:
    st.subheader("Lampiran Teknis & Uji Statistik")
    st.caption(
        "Bagian ini disediakan untuk keperluan verifikasi akademik dan transparansi proses pemodelan."
    )

    with st.expander("1. Uji Stasioneritas (Box-Cox, ADF, dan KPSS)"):
        st.dataframe(df_stat, use_container_width=True, hide_index=True)

    with st.expander("2. Perbandingan 13 Kandidat Model (AIC, BIC, dan Ljung-Box)"):
        st.dataframe(df_kandidat, use_container_width=True, hide_index=True)

    with st.expander("3. Koefisien & Uji Signifikansi Parameter Model Terpilih"):
        c_p1, c_p2 = st.columns(2)
        with c_p1:
            st.markdown(f"**{row_arima['Model']}**")
            st.dataframe(df_param_arima, use_container_width=True, hide_index=True)
        with c_p2:
            st.markdown(f"**{row_arimax['Model']}**")
            st.dataframe(df_param_arimax, use_container_width=True, hide_index=True)

    with st.expander("4. Uji Diagnostik Ljung-Box (model_df = 5)"):
        st.dataframe(df_lb, use_container_width=True, hide_index=True)
