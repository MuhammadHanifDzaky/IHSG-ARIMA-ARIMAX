import io
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

st.set_page_config(page_title="Peramalan IHSG: ARIMA vs ARIMAX", page_icon="📈", layout="wide")
st.title("📈 Peramalan IHSG: ARIMA vs ARIMAX")
st.caption("Dashboard analisis deret waktu berbasis notebook penelitian. Peramalan menggunakan data historis dan bukan prediksi pasar real-time.")

EXOG = ["USDIDR_lag1", "SP500_lag1", "VIX_lag1"]
VARS = ["IHSG"] + EXOG
KANDIDAT = [
    (0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1),
    (2, 1, 0), (0, 1, 2), (2, 1, 1), (1, 1, 2),
    (2, 1, 2), (3, 1, 0), (0, 1, 3), (5, 1, 0), (0, 1, 5)
]
ORDE = (5, 1, 0)

def load_prepare(raw):
    df = pd.read_csv(io.BytesIO(raw))
    required = ["Date", "IHSG", "USDIDR", "SP500", "VIX"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(missing)}")
    df_clean = df.copy()
    df_clean["Date"] = pd.to_datetime(df_clean["Date"], errors="coerce")
    for col in ["IHSG", "USDIDR", "SP500", "VIX"]:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
    df_clean = df_clean.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    n_awal = len(df_clean)
    for col in ["USDIDR", "SP500", "VIX"]:
        df_clean[f"{col}_lag1"] = df_clean[col].ffill().shift(1)
    kalender = df_clean[df_clean["IHSG"].notna()].reset_index(drop=True)
    final = kalender[["Date", "IHSG"] + EXOG].dropna().reset_index(drop=True)
    return df, df_clean, kalender, final, n_awal, len(kalender)

@st.cache_data(show_spinner="Menyiapkan data dan menghitung hasil analisis...")
def calculate(raw):
    df_raw, df_clean, kalender, final, n_awal, n_calendar = load_prepare(raw)
    if len(final) < 60:
        raise ValueError("Jumlah data siap analisis terlalu sedikit.")
    n_train = int(len(final) * .8)
    train = final.iloc[:n_train].copy().reset_index(drop=True)
    test = final.iloc[n_train:].copy().reset_index(drop=True)

    desc = final[VARS].describe().T
    desc["median"] = final[VARS].median()
    desc = desc[["count","mean","median","std","min","25%","50%","75%","max"]]

    stationarity = []
    for col in VARS:
        lam = stats.boxcox(train[col])[1]
        a0 = adfuller(train[col], autolag="AIC")
        k0 = kpss(train[col], regression="c", nlags="auto")
        d = train[col].diff().dropna()
        a1 = adfuller(d, autolag="AIC")
        k1 = kpss(d, regression="c", nlags="auto")
        stationarity.append({"Variabel":col,"Lambda_BoxCox":lam,"ADF_Level":a0[0],"p_ADF_Level":a0[1],
          "KPSS_Level":k0[0],"p_KPSS_Level":k0[1],"ADF_Diff1":a1[0],"p_ADF_Diff1":a1[1],
          "KPSS_Diff1":k1[0],"p_KPSS_Diff1":k1[1]})
    stationarity = pd.DataFrame(stationarity).round(4)

    candidate_rows = []
    for typ in ["ARIMA","ARIMAX"]:
        for order in KANDIDAT:
            mod = SARIMAX(train["IHSG"], exog=(train[EXOG] if typ=="ARIMAX" else None), order=order).fit(disp=False)
            lb = acorr_ljungbox(mod.resid.iloc[1:], lags=[1,5,10], model_df=order[0]+order[2], return_df=True)
            candidate_rows.append({"Jenis":typ,"Model":f"{typ}{order}","Jml_Param (k)":len(mod.params),
                "AIC":mod.aic,"BIC":mod.bic,"LB_p1":lb.loc[1,"lb_pvalue"],
                "LB_p5":lb.loc[5,"lb_pvalue"],"LB_p10":lb.loc[10,"lb_pvalue"]})
    candidates = pd.DataFrame(candidate_rows)
    for typ in ["ARIMA","ARIMAX"]:
        mask = candidates["Jenis"] == typ
        candidates.loc[mask,"Selisih_AIC"] = candidates.loc[mask,"AIC"] - candidates.loc[mask,"AIC"].min()
        candidates.loc[mask,"Selisih_BIC"] = candidates.loc[mask,"BIC"] - candidates.loc[mask,"BIC"].min()
    candidates = candidates[["Jenis","Model","Jml_Param (k)","AIC","Selisih_AIC","BIC","Selisih_BIC","LB_p1","LB_p5","LB_p10"]].round(4)

    best_a = SARIMAX(train["IHSG"], order=ORDE).fit(disp=False)
    best_x = SARIMAX(train["IHSG"], exog=train[EXOG], order=ORDE).fit(disp=False)
    resid_a, resid_x = best_a.resid.iloc[1:], best_x.resid.iloc[1:]
    params_a = pd.DataFrame({"Parameter":best_a.params.index,"Koefisien":best_a.params.values,
        "Std. Error":best_a.bse.values,"z-stat":best_a.zvalues.values,"p-value":best_a.pvalues.values}).round(4)
    params_x = pd.DataFrame({"Parameter":best_x.params.index,"Koefisien":best_x.params.values,
        "Std. Error":best_x.bse.values,"z-stat":best_x.zvalues.values,"p-value":best_x.pvalues.values}).round(4)
    lb_a = acorr_ljungbox(resid_a,lags=[1,5,10],model_df=5,return_df=True).reset_index()
    lb_a.columns=["Lag","LB_Stat_ARIMA","p_value_ARIMA"]
    lb_x = acorr_ljungbox(resid_x,lags=[1,5,10],model_df=5,return_df=True).reset_index()
    lb_x.columns=["Lag","LB_Stat_ARIMAX","p_value_ARIMAX"]
    lb = pd.merge(lb_a,lb_x,on="Lag").round(4)
    arch_rows=[]
    for lag in [1,5,10]:
        aa=het_arch(resid_a,nlags=lag); xx=het_arch(resid_x,nlags=lag)
        arch_rows.append({"Lag":lag,"ARCH Stat ARIMA":aa[0],"p-value ARIMA":aa[1],
                          "ARCH Stat ARIMAX":xx[0],"p-value ARIMAX":xx[1]})
    arch=pd.DataFrame(arch_rows).round(4)

    apply_a=best_a.apply(final["IHSG"])
    pred_a=apply_a.fittedvalues.iloc[n_train:].reset_index(drop=True)
    apply_x=best_x.apply(final["IHSG"],exog=final[EXOG])
    pred_x=apply_x.fittedvalues.iloc[n_train:].reset_index(drop=True)
    actual=test["IHSG"].reset_index(drop=True)
    def metrics(y,p,name):
        mse=mean_squared_error(y,p)
        return {"Model":name,"MSE":mse,"RMSE":np.sqrt(mse),
                "MAPE (%)":mean_absolute_percentage_error(y,p)*100}
    evaluation=pd.DataFrame([metrics(actual,pred_a,"ARIMA(5,1,0)"),metrics(actual,pred_x,"ARIMAX(5,1,0)")]).round(4)
    forecast_test=pd.DataFrame({"Tanggal":test["Date"].dt.strftime("%Y-%m-%d"),"IHSG_Aktual":actual,
        "Ramalan_ARIMA":pred_a,"Galat_ARIMA":actual-pred_a,
        "Ramalan_ARIMAX":pred_x,"Galat_ARIMAX":actual-pred_x}).round(4)
    # Kembalikan hanya objek data yang diperlukan UI; jangan cache seluruh locals()
    # karena hasil fit SARIMAX mengandung objek yang tidak selalu dapat di-pickle.
    return {
        "df_raw": df_raw, "n_awal": n_awal, "n_calendar": n_calendar,
        "final": final, "train": train, "test": test, "desc": desc,
        "stationarity": stationarity, "candidates": candidates,
        "params_a": params_a, "params_x": params_x,
        "resid_a": resid_a, "resid_x": resid_x, "lb": lb, "arch": arch,
        "evaluation": evaluation, "forecast_test": forecast_test,
        "pred_a": pred_a, "pred_x": pred_x
    }

with st.sidebar:
    st.header("Pengaturan data")
    uploaded=st.file_uploader("Unggah dataset CSV",type=["csv"])
    st.caption("Kolom wajib: Date, IHSG, USDIDR, SP500, VIX.")
    st.caption("Penyelarasan eksogen: forward-fill pada kalender penuh, lalu shift(1).")
if uploaded is None:
    st.info("Unggah berkas `dataset_ihsg_eksogen.csv` untuk menjalankan dashboard.")
    st.stop()
try:
    R=calculate(uploaded.getvalue())
except Exception as e:
    st.error(f"Analisis gagal dijalankan: {e}")
    st.stop()

final,train,test=R["final"],R["train"],R["test"]
tabs=st.tabs(["1 · Data","2 · Stasioneritas","3 · Pemilihan Model","4 · Evaluasi","5 · Ramalan"])

with tabs[0]:
    st.subheader("Gambaran data dan statistik deskriptif")
    c=st.columns(4)
    c[0].metric("Baris awal",f'{R["n_awal"]:,}')
    c[1].metric("Hari perdagangan IHSG",f'{R["n_calendar"]:,}')
    c[2].metric("Siap analisis",f'{len(final):,}')
    c[3].metric("Data latih / uji",f'{len(train):,} / {len(test):,}')
    st.caption(f'Latih: {train.Date.min().date()} s.d. {train.Date.max().date()} · Uji: {test.Date.min().date()} s.d. {test.Date.max().date()}')
    st.markdown("#### Statistik deskriptif")
    st.dataframe(R["desc"].round(4),use_container_width=True)
    st.markdown("#### Korelasi Pearson")
    st.dataframe(final[VARS].corr().round(4),use_container_width=True)
    st.markdown("#### Grafik deret waktu")
    fig,axes=plt.subplots(4,1,figsize=(12,9),sharex=True)
    for ax,col in zip(axes,VARS):
        ax.plot(final.Date,final[col],linewidth=1); ax.set_title(col); ax.grid(alpha=.3)
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with st.expander("Audit data mentah"):
        st.write("Jumlah nilai kosong per kolom")
        st.dataframe(R["df_raw"].isna().sum().rename("Jumlah NA").to_frame())
        st.write("Duplikasi tanggal:",R["df_raw"]["Date"].duplicated().sum() if "Date" in R["df_raw"] else "Kolom Date tidak ditemukan")
        st.write("Nilai <= 0 per variabel")
        st.dataframe(pd.DataFrame({x:[(pd.to_numeric(R["df_raw"][x],errors="coerce")<=0).sum()] for x in ["IHSG","USDIDR","SP500","VIX"] if x in R["df_raw"]},index=["Jumlah"]).T)

with tabs[1]:
    st.subheader("Uji stasioneritas dan Box-Cox (data latih)")
    st.caption("ADF: H0 mengandung akar unit. KPSS: H0 stasioner. Batas signifikansi 5%.")
    st.dataframe(R["stationarity"],use_container_width=True)
    st.markdown("#### Kesimpulan berdasarkan p-value")
    for _,row in R["stationarity"].iterrows():
        with st.expander(row["Variabel"]):
            for label,p_adf,p_kpss in [("Level",row["p_ADF_Level"],row["p_KPSS_Level"]),("Differencing orde 1",row["p_ADF_Diff1"],row["p_KPSS_Diff1"])]:
                st.markdown(f"**{label}**")
                st.write(f"ADF p-value {p_adf:.4f}: {'stasioner menurut ADF' if p_adf<.05 else 'belum stasioner menurut ADF'}.")
                st.write(f"KPSS p-value {p_kpss:.4f}: {'tidak stasioner menurut KPSS' if p_kpss<.05 else 'stasioner menurut KPSS'}.")
    diff=train["IHSG"].diff().dropna()
    fig,ax=plt.subplots(figsize=(11,3)); ax.plot(train.Date.iloc[1:],diff); ax.axhline(0,ls="--"); ax.set_title("IHSG setelah differencing orde 1"); ax.grid(alpha=.3); st.pyplot(fig); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4)); plot_acf(diff,lags=20,ax=axes[0]); plot_pacf(diff,lags=20,ax=axes[1],method="ywm"); st.pyplot(fig); plt.close(fig)

with tabs[2]:
    st.subheader("Perbandingan 13 kandidat ARIMA dan ARIMAX")
    st.caption("Seleksi kandidat mengikuti notebook: AIC, BIC, dan Ljung-Box pada lag 1, 5, 10 (model_df = p + q).")
    st.markdown("#### Kandidat ARIMA")
    st.dataframe(R["candidates"].query("Jenis == 'ARIMA'").drop(columns="Jenis"),use_container_width=True)
    st.markdown("#### Kandidat ARIMAX")
    st.dataframe(R["candidates"].query("Jenis == 'ARIMAX'").drop(columns="Jenis"),use_container_width=True)
    st.markdown("#### Uji signifikansi parameter model akhir")
    left,right=st.columns(2)
    with left:
        st.write("ARIMA(5,1,0)"); st.dataframe(R["params_a"],use_container_width=True)
    with right:
        st.write("ARIMAX(5,1,0)"); st.dataframe(R["params_x"],use_container_width=True)
    st.info("Notebook juga memeriksa ARIMA(2,1,2), ARIMAX(2,1,2), dan varian ARIMAX(5,1,0) dengan SP500_lag1 saja sebagai pembanding signifikansi. Tabel kandidat dan model utama di atas mengikuti konfigurasi utama notebook.")

with tabs[3]:
    st.subheader("Diagnostik residual dan evaluasi data uji")
    st.markdown("#### Rata-rata residual")
    st.dataframe(pd.DataFrame({"Model":["ARIMA(5,1,0)","ARIMAX(5,1,0)"],"Rata-rata residual":[R["resid_a"].mean(),R["resid_x"].mean()]}).round(4),use_container_width=True)
    st.markdown("#### Uji Ljung-Box (model_df = 5)")
    st.dataframe(R["lb"],use_container_width=True)
    st.caption("Pada lag 1 dan 5, p-value dapat bernilai NaN karena lag ≤ p + q. Interpretasi uji signifikansi dibaca pada lag yang derajat bebasnya positif.")
    st.markdown("#### Uji ARCH-LM")
    st.dataframe(R["arch"],use_container_width=True)
    st.markdown("#### Metrik evaluasi pada data uji")
    st.dataframe(R["evaluation"],use_container_width=True)
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    axes[0,0].plot(train.Date.iloc[1:],R["resid_a"]); axes[0,0].axhline(0,ls="--"); axes[0,0].set_title("Residual ARIMA")
    plot_acf(R["resid_a"],lags=10,ax=axes[0,1])
    axes[1,0].plot(train.Date.iloc[1:],R["resid_x"]); axes[1,0].axhline(0,ls="--"); axes[1,0].set_title("Residual ARIMAX")
    plot_acf(R["resid_x"],lags=10,ax=axes[1,1])
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,4))
    ax.plot(test.Date,test.IHSG,label="IHSG Aktual")
    ax.plot(test.Date,R["pred_a"],label="Ramalan ARIMA",ls="--")
    ax.plot(test.Date,R["pred_x"],label="Ramalan ARIMAX",ls=":")
    ax.set_title("Aktual vs Ramalan pada Data Uji"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)

with tabs[4]:
    st.subheader("Hasil peramalan one-step-ahead pada data uji")
    st.write("Parameter model diestimasi menggunakan data latih, kemudian diterapkan pada rangkaian data untuk menghasilkan ramalan satu langkah ke depan.")
    st.dataframe(R["forecast_test"],use_container_width=True)
    st.markdown("#### Ringkasan akurasi")
    st.dataframe(R["evaluation"],use_container_width=True)
    st.download_button("Unduh hasil ramalan CSV",R["forecast_test"].to_csv(index=False).encode("utf-8"),"ramalan_data_uji.csv","text/csv")

# Export tabel penelitian seperti notebook
sheets={
 "Deskriptif":R["desc"].reset_index().rename(columns={"index":"Variabel"}),
 "Korelasi":final[VARS].corr().reset_index().rename(columns={"index":"Variabel"}),
 "Stasioneritas":R["stationarity"],
 "Kandidat_Model":R["candidates"],
 "Param_ARIMA":R["params_a"],"Param_ARIMAX":R["params_x"],
 "Ljung_Box":R["lb"],"ARCH_LM":R["arch"],
 "Evaluasi":R["evaluation"],"Ramalan_Uji":R["forecast_test"]
}
buf=io.BytesIO()
with pd.ExcelWriter(buf,engine="openpyxl") as writer:
    for name,frame in sheets.items():
        frame.to_excel(writer,sheet_name=name[:31],index=False)
st.divider()
st.download_button("📥 Unduh seluruh tabel hasil penelitian (Excel)",buf.getvalue(),"hasil_penelitian_arima_arimax.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
