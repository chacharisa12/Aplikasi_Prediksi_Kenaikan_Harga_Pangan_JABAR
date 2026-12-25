
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go


# ==============================
# KONFIGURASI
# ==============================
st.set_page_config(
    page_title="Pangan Jabar | Prediksi Harga",
    page_icon="🌾",
    layout="wide"
)


# ==============================
# CUSTOM CSS
# ==============================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

/* GLOBAL */
.stApp {
    background: #F4F7F5;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

.stApp * {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* HEADER */
.header-box {
    background: linear-gradient(120deg, #173B35, #327653);
    padding: 32px;
    border-radius: 18px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 5px 18px rgba(23, 59, 53, 0.12);
}

.header-box h1 {
    color: white !important;
    font-size: 32px !important;
    font-weight: 800 !important;
    margin-bottom: 8px;
}

.header-box h2 {
    color: white !important;
    font-size: 23px !important;
    font-weight: 700 !important;
}

.header-box p {
    color: #D7E9DF;
    font-size: 14px;
}

/* JUDUL SECTION */
.stApp [data-testid="stHeading"] h2 {
    font-size: 28px !important;
    font-weight: 800 !important;
    color: #244B3B !important;
}

.stApp [data-testid="stHeading"] h3 {
    font-size: 23px !important;
    font-weight: 700 !important;
    color: #244B3B !important;
}

/* KARTU INFORMASI */
.info-card {
    background: #FFFFFF;
    border: 1px solid #E1EAE3;
    border-radius: 16px;
    min-height: 112px;
    padding: 20px 12px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    box-shadow: 0 3px 12px rgba(30, 65, 45, 0.045);
}

.info-label {
    color: #748278;
    font-size: 13px;
    font-weight: 500;
    font-style: normal;
    text-align: center;
    margin-bottom: 9px;
}

.info-value {
    color: #263D31;
    font-size: 25px;
    font-weight: 700;
    font-style: normal;
    text-align: center;
    line-height: 1.3;
    overflow-wrap: anywhere;
}

/* KARTU PROBABILITAS */
.prob-card {
    background: #FFFFFF;
    border: 1px solid #E1EAE3;
    border-radius: 16px;
    min-height: 112px;
    padding: 20px 12px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    box-shadow: 0 3px 12px rgba(30, 65, 45, 0.045);
}

.prob-label {
    color: #748278;
    font-size: 13px;
    font-weight: 500;
    text-align: center;
    margin-bottom: 9px;
}

.prob-value {
    font-size: 29px;
    font-weight: 800;
    text-align: center;
    line-height: 1.3;
}

/* HASIL PREDIKSI */
.result-card {
    background: linear-gradient(120deg, #FFFFFF, #F0F7F1);
    border: 1px solid #DFEAE1;
    border-left: 6px solid #39865B;
    border-radius: 16px;
    padding: 26px 30px;
    margin: 12px 0 22px 0;
    box-shadow: 0 4px 14px rgba(30, 65, 45, 0.05);
}

.result-label {
    color: #748278;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.result-value {
    font-size: 36px;
    font-weight: 800;
    margin-top: 8px;
}

.result-card p {
    font-size: 14px;
    line-height: 1.7;
}

/* TOMBOL */
div.stButton > button {
    background: linear-gradient(120deg, #28634E, #39865B);
    color: white;
    border-radius: 11px;
    border: none;
    height: 48px;
    font-weight: 700;
    width: 100%;
    transition: 0.2s ease;
}

div.stButton > button:hover {
    background: #173B35;
    color: white;
    border: none;
}

/* INTERPRETASI */
.interpretasi-card {
    background: linear-gradient(135deg, #FFFFFF, #F0F6F1);
    border: 1px solid #DCE9DF;
    border-left: 5px solid #39865B;
    border-radius: 15px;
    padding: 24px 26px;
    margin-top: 12px;
}

.interpretasi-title {
    font-size: 17px;
    font-weight: 800;
    color: #205C3C;
    margin-bottom: 12px;
}

.interpretasi-text {
    font-size: 14px;
    font-weight: 500;
    line-height: 1.9;
    color: #43564A;
    margin-bottom: 0;
}

.interpretasi-note {
    font-size: 12px;
    color: #7B8B80;
    line-height: 1.7;
    margin-top: 14px;
}

/* FOOTER */
.footer {
    text-align: center;
    color: #849087;
    font-size: 12px;
    padding-top: 25px;
}
</style>
""", unsafe_allow_html=True)


# ==============================
# LOAD MODEL
# ==============================
@st.cache_resource
def load_bundle():
    with open(
        Path(__file__).with_name("model_streamlit.pkl"),
        "rb"
    ) as f:
        return pickle.load(f)


try:
    bundle = load_bundle()

except FileNotFoundError:
    st.error(
        "File model_streamlit.pkl belum ditemukan. "
        "Pastikan file berada di folder yang sama dengan app.py."
    )
    st.stop()


# ==============================
# HEADER
# ==============================
st.markdown("""
<div class="header-box">
    <h1>🌾 PANGAN JABAR</h1>
    <h2>Prediksi Arah Harga Pangan</h2>
    <p>
        Sistem prediksi arah perubahan harga komoditas
        pangan di wilayah Jawa Barat.
    </p>
</div>
""", unsafe_allow_html=True)


# ==============================
# INPUT PREDIKSI
# ==============================
st.subheader("📋 Input Prediksi")

st.write(
    "Tentukan jenis pasar, komoditas, dan tanggal "
    "untuk melihat hasil prediksi."
)

col1, col2, col3 = st.columns(3)

with col1:
    pasar = st.selectbox(
        "Jenis Pasar",
        list(bundle["model_tanggal"])
    )

with col2:
    komoditas = st.selectbox(
        "Komoditas",
        sorted(
            bundle["data"][pasar]["komoditas"].unique()
        )
    )

with col3:
    tanggal = st.date_input(
        "Tanggal Prediksi",
        format="DD/MM/YYYY"
    )

t = pd.Timestamp(tanggal)

st.write("")


# ==============================
# PROSES PREDIKSI
# ==============================
if st.button("🔍 Generate Prediksi", type="primary"):

    with st.spinner("Sedang memproses prediksi..."):

        sudut = 2 * np.pi * t.dayofyear / 365.25

        X = pd.DataFrame([{
            "komoditas": komoditas,
            "season_sin": np.sin(sudut),
            "season_cos": np.cos(sudut),
            "dayofweek": t.dayofweek
        }])

        m = bundle["model_tanggal"][pasar]

        p = m["model"].predict_proba(
            X[bundle["fitur_tanggal"]]
        )[0]

        peluang = dict(
            zip(m["label_encoder"].classes_, p)
        )

        hasil = max(peluang, key=peluang.get)
        probabilitas = peluang[hasil]

    warna = {
        "Naik": "#D97757",
        "Stabil": "#39865B",
        "Turun": "#5285B8"
    }

    deskripsi = {
        "Naik": "Model mengklasifikasikan arah harga ke kategori naik.",
        "Stabil": "Model mengklasifikasikan arah harga ke kategori stabil.",
        "Turun": "Model mengklasifikasikan arah harga ke kategori turun."
    }


    # ==============================
    # HASIL PREDIKSI
    # ==============================
    st.divider()
    st.subheader("📊 Hasil Prediksi")

    
    st.markdown(
        f"""<div class="result-card">
        <div class="result-label">
        HASIL PREDIKSI ARAH HARGA
        </div>
        <div class="result-value" style="color:{warna[hasil]}">
        {hasil.upper()}
        </div>
        <p style="color:#687A70; margin-bottom:0;">
        {deskripsi[hasil]}
        </p>
        </div>""",
        unsafe_allow_html=True)



    # ==============================
    # INFORMASI PREDIKSI
    # ==============================
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-label">Komoditas</div>
                <div class="info-value">{komoditas}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-label">Jenis Pasar</div>
                <div class="info-value">{pasar}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-label">Tanggal</div>
                <div class="info-value">{t.strftime("%d-%m-%Y")}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


    # ==============================
    # DISTRIBUSI PROBABILITAS
    # ==============================
    st.write("")
    st.subheader("📈 Distribusi Probabilitas")

    kolom = st.columns(3)

    for col, kelas in zip(
        kolom,
        ["Naik", "Stabil", "Turun"]
    ):
        nilai = peluang.get(kelas, 0)

        with col:
            st.markdown(
                f"""
                <div class="prob-card">
                    <div class="prob-label">
                        Peluang {kelas}
                    </div>
                    <div class="prob-value" style="color:{warna[kelas]}">
                        {nilai:.1%}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


    # ==============================
    # GRAFIK
    # ==============================
    st.write("")

    fig = go.Figure(
        go.Bar(
            x=["Naik", "Stabil", "Turun"],
            y=[
                peluang.get("Naik", 0) * 100,
                peluang.get("Stabil", 0) * 100,
                peluang.get("Turun", 0) * 100
            ],
            marker_color=[
                "#D97757",
                "#39865B",
                "#5285B8"
            ],
            text=[
                f"{peluang.get(k, 0):.1%}"
                for k in ["Naik", "Stabil", "Turun"]
            ],
            textposition="outside"
        )
    )

    fig.update_layout(
        title=dict(
            text="Perbandingan Peluang Setiap Kategori",
            font=dict(
                family="Plus Jakarta Sans",
                size=19,
                color="#244B3B"
            ),
            x=0.02,
            xanchor="left"
        ),
        yaxis_title="Probabilitas (%)",
        yaxis=dict(
            range=[
                0,
                max(100, max(peluang.values()) * 115)
            ],
            gridcolor="#E9EFEB",
            zeroline=False,
            title_font=dict(
                size=12,
                family="Plus Jakarta Sans"
            ),
            tickfont=dict(
                size=11,
                family="Plus Jakarta Sans"
            )
        ),
        xaxis=dict(
            title="Arah Perubahan Harga",
            title_font=dict(
                size=12,
                family="Plus Jakarta Sans"
            ),
            tickfont=dict(
                size=12,
                family="Plus Jakarta Sans"
            ),
            showgrid=False
        ),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(
            family="Plus Jakarta Sans",
            color="#52645A"
        ),
        height=400,
        showlegend=False,
        bargap=0.25,
        margin=dict(t=75, b=55, l=45, r=30)
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )


    # ==============================
    # INTERPRETASI
    # ==============================
    
    st.markdown(
        f"""<div class="interpretasi-card">
        <div class="interpretasi-title">
        💡 Ringkasan Analisis Prediksi
        </div>
        <p class="interpretasi-text">
        Berdasarkan hasil klasifikasi model,
        komoditas <b>{komoditas}</b> pada pasar
        <b>{pasar}</b> tanggal <b>{t:%d-%m-%Y}</b>
        diprediksi memiliki arah perubahan harga
        <b style="color:{warna[hasil]};">{hasil.upper()}</b>
        dengan probabilitas sebesar
        <b style="color:{warna[hasil]};">{probabilitas:.1%}</b>.
        </p>
        <p class="interpretasi-note">
        Catatan: Nilai probabilitas menunjukkan tingkat
        keyakinan model terhadap hasil klasifikasi,
        bukan jaminan perubahan harga aktual.
        </p>
        </div>""",
        unsafe_allow_html=True)
