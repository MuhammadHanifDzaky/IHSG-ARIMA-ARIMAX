import io
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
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
        "candidates": candidates,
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
tabs=st.tabs(["1 · Data","2 · Pemilihan Model","3 · Evaluasi","4 · Ramalan"])

with tabs[0]:
    st.subheader("Gambaran data dan statistik deskriptif")
    c=st.columns(5)
    c[0].metric("Baris awal",f'{R["n_awal"]:,}')
    c[1].metric("Hari bursa IHSG",f'{R["n_calendar"]:,}')
    c[2].metric("Siap dianalisis",f'{len(final):,}')
    c[3].metric("Data latih (80%)",f'{len(train):,}')
    c[4].metric("Data uji (20%)",f'{len(test):,}')
    st.caption(f'Periode latih: {train.Date.min().date()} – {train.Date.max().date()} | Periode uji: {test.Date.min().date()} – {test.Date.max().date()}')
    st.info("Cara membaca: data dibagi berdasarkan urutan waktu, bukan diacak. Model belajar dari periode latih, lalu kinerjanya diperiksa pada periode uji yang datang setelahnya.")
    st.markdown("#### Statistik deskriptif")
    st.dataframe(R["desc"].round(4),use_container_width=True)
    st.caption("Rata-rata menunjukkan nilai tipikal, sedangkan standar deviasi menggambarkan seberapa besar variasi data. Nilai IHSG dan variabel lain memiliki satuan berbeda, jadi jangan membandingkan besar angkanya secara langsung.")
    st.markdown("#### Hubungan awal antarvariabel")
    corr=final[VARS].corr()
    st.dataframe(corr.round(4),use_container_width=True)
    ihsg_corr=corr.loc["IHSG",["USDIDR_lag1","SP500_lag1","VIX_lag1"]]
    strongest=ihsg_corr.abs().idxmax()
    st.markdown("**Interpretasi sederhana**")
    st.write(
        f"Pada data level, hubungan linear IHSG paling kuat secara absolut terlihat dengan {strongest.replace('_lag1','')} "
        f"(korelasi {ihsg_corr[strongest]:+.3f}). Hubungan ini hanya gambaran awal, bukan bukti bahwa variabel tersebut menyebabkan IHSG naik atau turun."
    )
    st.caption("Korelasi positif berarti kedua variabel cenderung bergerak searah; korelasi negatif berarti cenderung berlawanan arah. Korelasi tidak membuktikan sebab-akibat.")
    st.markdown("#### Pergerakan data dari waktu ke waktu")
    fig,axes=plt.subplots(4,1,figsize=(12,9),sharex=True)
    for ax,col in zip(axes,VARS):
        ax.plot(final.Date,final[col],linewidth=1); ax.set_title(col); ax.grid(alpha=.3)
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    with st.expander("Audit kualitas dataset"):
        st.write("Jumlah nilai kosong per kolom")
        st.dataframe(R["df_raw"].isna().sum().rename("Jumlah NA").to_frame())
        st.write("Duplikasi tanggal:",R["df_raw"]["Date"].duplicated().sum() if "Date" in R["df_raw"] else "Kolom Date tidak ditemukan")
        st.write("Nilai <= 0 per variabel")
        st.dataframe(pd.DataFrame({x:[(pd.to_numeric(R["df_raw"][x],errors="coerce")<=0).sum()] for x in ["IHSG","USDIDR","SP500","VIX"] if x in R["df_raw"]},index=["Jumlah"]).T)
    with st.expander("Apa maksud variabel eksogen dan lag-1?"):
        st.write("Variabel eksogen adalah informasi tambahan di luar IHSG yang digunakan untuk membantu menjelaskan pergerakannya. Lag-1 berarti nilai variabel tambahan diambil dari sesi sebelumnya agar model tidak memakai informasi yang belum tersedia pada saat IHSG diamati.")

with tabs[1]:
    st.subheader("Pemilihan model ARIMA dan ARIMAX")
    st.write("Kedua pendekatan mencoba mengenali pola IHSG dari waktu ke waktu. ARIMAX menambahkan informasi dari nilai tukar USD/IDR, indeks S&P 500, dan VIX periode sebelumnya.")
    st.caption("Sebanyak 13 kombinasi model diuji untuk masing-masing pendekatan. AIC dan BIC digunakan untuk membandingkan kecocokan model dengan mempertimbangkan kompleksitas; nilai lebih kecil umumnya lebih baik.")
    st.markdown("#### Kandidat ARIMA")
    arima_table=R["candidates"].query("Jenis == 'ARIMA'").drop(columns="Jenis")
    st.dataframe(arima_table,use_container_width=True)
    best_arima_aic=arima_table.loc[arima_table["AIC"].idxmin()]
    st.info(f"Di antara kandidat ARIMA, AIC terendah dimiliki {best_arima_aic['Model']} (AIC {best_arima_aic['AIC']:.2f}). Namun pemilihan model akhir juga mempertimbangkan diagnostik residual, bukan AIC saja.")
    st.markdown("#### Kandidat ARIMAX")
    arimax_table=R["candidates"].query("Jenis == 'ARIMAX'").drop(columns="Jenis")
    st.dataframe(arimax_table,use_container_width=True)
    best_arimax_aic=arimax_table.loc[arimax_table["AIC"].idxmin()]
    st.info(f"Di antara kandidat ARIMAX, AIC terendah dimiliki {best_arimax_aic['Model']} (AIC {best_arimax_aic['AIC']:.2f}). Model akhir yang dibandingkan pada evaluasi adalah ARIMA(5,1,0) dan ARIMAX(5,1,0), sesuai rancangan notebook.")
    st.markdown("#### Parameter pada model yang dibandingkan")
    left,right=st.columns(2)
    with left:
        st.write("**ARIMA(5,1,0)**")
        st.dataframe(R["params_a"],use_container_width=True)
    with right:
        st.write("**ARIMAX(5,1,0)**")
        st.dataframe(R["params_x"],use_container_width=True)
    exog_params=R["params_x"].set_index("Parameter")
    if "SP500_lag1" in exog_params.index:
        p_sp=exog_params.loc["SP500_lag1","p-value"]
        p_usd=exog_params.loc["USDIDR_lag1","p-value"]
        p_vix=exog_params.loc["VIX_lag1","p-value"]
        st.markdown("**Apa arti parameter ARIMAX?**")
        st.write(f"Pada tingkat signifikansi 5%, SP500 dari sesi sebelumnya memiliki hubungan statistik yang signifikan dengan IHSG (p-value {p_sp:.4f}). USD/IDR (p-value {p_usd:.4f}) dan VIX (p-value {p_vix:.4f}) belum menunjukkan signifikansi statistik secara individual pada model ini.")
        st.caption("Signifikan secara statistik bukan berarti menjadi penyebab langsung. Hasil ini juga tidak otomatis berarti variabel yang tidak signifikan harus selalu dihapus; keputusan model mempertimbangkan rancangan dan evaluasi keseluruhan.")

with tabs[2]:
    st.subheader("Seberapa baik model menggambarkan data?")
    st.markdown("#### Pemeriksaan pola kesalahan model")
    resid_summary=pd.DataFrame({"Model":["ARIMA(5,1,0)","ARIMAX(5,1,0)"],"Rata-rata residual":[R["resid_a"].mean(),R["resid_x"].mean()]})
    st.dataframe(resid_summary.round(4),use_container_width=True)
    st.caption("Residual adalah selisih antara nilai aktual dan nilai yang diperkirakan model. Rata-rata yang dekat nol menunjukkan kesalahan tidak terlalu condong ke satu arah.")
    st.markdown("#### Apakah kesalahan masih berpola dari waktu ke waktu?")
    st.dataframe(R["lb"],use_container_width=True)
    p_lb_a=float(R["lb"].loc[R["lb"]["Lag"]==10,"p_value_ARIMA"].iloc[0])
    p_lb_x=float(R["lb"].loc[R["lb"]["Lag"]==10,"p_value_ARIMAX"].iloc[0])
    if p_lb_a>.05 and p_lb_x>.05:
        st.success(f"Pada lag 10, kedua model tidak menunjukkan bukti autokorelasi residual yang signifikan pada taraf 5% (ARIMA p={p_lb_a:.4f}; ARIMAX p={p_lb_x:.4f}). Artinya, pola kesalahan yang diuji relatif sudah tertangkap model.")
    else:
        st.warning(f"Pada lag 10, setidaknya satu model masih menunjukkan indikasi pola pada residual (ARIMA p={p_lb_a:.4f}; ARIMAX p={p_lb_x:.4f}).")
    st.caption("Nilai p-value yang kosong pada lag 1 dan 5 terjadi karena penyesuaian jumlah parameter model. Karena itu, interpretasi utama pada konfigurasi ini dilihat pada lag 10.")
    st.markdown("#### Apakah besar kesalahan berubah-ubah?")
    st.dataframe(R["arch"],use_container_width=True)
    arch10=R["arch"].loc[R["arch"]["Lag"]==10].iloc[0]
    st.warning(f"Uji ARCH-LM pada lag 10 menghasilkan p-value ARIMA {arch10['p-value ARIMA']:.4g} dan ARIMAX {arch10['p-value ARIMAX']:.4g}. Keduanya di bawah 0,05, sehingga masih ada indikasi perubahan varians kesalahan dari waktu ke waktu. Ini merupakan keterbatasan yang perlu dicatat.")
    st.markdown("#### Perbandingan nilai aktual dan hasil model")
    st.dataframe(R["evaluation"],use_container_width=True)
    evaltab=R["evaluation"].set_index("Model")
    rmse_a=float(evaltab.loc["ARIMA(5,1,0)","RMSE"])
    rmse_x=float(evaltab.loc["ARIMAX(5,1,0)","RMSE"])
    mape_a=float(evaltab.loc["ARIMA(5,1,0)","MAPE (%)"])
    mape_x=float(evaltab.loc["ARIMAX(5,1,0)","MAPE (%)"])
    st.markdown("**Interpretasi hasil evaluasi**")
    st.write(f"ARIMAX memiliki RMSE {rmse_x:.2f}, sedikit lebih rendah daripada ARIMA ({rmse_a:.2f}). MAPE ARIMAX sebesar {mape_x:.4f}% dibanding ARIMA {mape_a:.4f}%. Jadi, pada periode uji ini ARIMAX memberikan hasil yang sedikit lebih akurat, tetapi selisihnya relatif kecil.")
    st.caption("RMSE mengukur besarnya kesalahan dalam satuan poin IHSG (lebih kecil lebih baik). MAPE menunjukkan rata-rata kesalahan dalam persentase (lebih kecil lebih baik).")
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

with tabs[3]:
    st.subheader("Hasil peramalan pada periode uji")
    st.write("Tabel ini membandingkan IHSG aktual dengan hasil perkiraan kedua model pada setiap tanggal dalam data uji.")
    st.dataframe(R["forecast_test"],use_container_width=True)
    st.info("Peramalan ini merupakan simulasi historis one-step-ahead: model menggunakan informasi yang tersedia sampai sesi sebelumnya untuk memperkirakan sesi berikutnya. Hasil ini bukan prediksi IHSG hari ini atau rekomendasi investasi.")
    st.markdown("#### Ringkasan akurasi")
    st.dataframe(R["evaluation"],use_container_width=True)
    st.download_button("Unduh hasil ramalan CSV",R["forecast_test"].to_csv(index=False).encode("utf-8"),"ramalan_data_uji.csv","text/csv")

# Export tabel penelitian seperti notebook
sheets={
 "Deskriptif":R["desc"].reset_index().rename(columns={"index":"Variabel"}),
 "Korelasi":final[VARS].corr().reset_index().rename(columns={"index":"Variabel"}),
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
