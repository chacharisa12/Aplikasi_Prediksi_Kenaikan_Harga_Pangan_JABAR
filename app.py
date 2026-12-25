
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
.stApp {
    background-color: #F5F7F5;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

.header-box {
    background: linear-gradient(120deg, #173B35, #28634E);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.header-box h1 {
    color: white;
    font-size: 32px;
    margin-bottom: 8px;
}

.header-box p {
    color: #D7E9DF;
    font-size: 15px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E4EAE5;
}

div.stButton > button {
    background-color: #28634E;
    color: white;
    border-radius: 10px;
    border: none;
    height: 48px;
    font-weight: 600;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #173B35;
    color: white;
}

.result-card {
    background: white;
    border-radius: 14px;
    padding: 25px;
    border: 1px solid #E3EAE4;
    margin: 10px 0 20px 0;
}

.result-label {
    color: #687A70;
    font-size: 14px;
    font-weight: 600;
}

.result-value {
    font-size: 35px;
    font-weight: 800;
    margin-top: 8px;
}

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
    <h2 style="color:white; margin-bottom:8px;">
        Prediksi Arah Harga Pangan
    </h2>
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

    # ==============================
    # HASIL PREDIKSI
    # ==============================
    st.divider()
    st.subheader("📊 Hasil Prediksi")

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

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">HASIL PREDIKSI ARAH HARGA</div>
            <div class="result-value" style="color:{warna[hasil]}">
                {hasil.upper()}
            </div>
            <p style="color:#687A70; margin-bottom:0;">
                {deskripsi[hasil]}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ==============================
    # INFORMASI PREDIKSI
    # ==============================
    c1, c2, c3 = st.columns(3)

    c1.metric("Komoditas", komoditas)
    c2.metric("Jenis Pasar", pasar)
    c3.metric("Tanggal", t.strftime("%d-%m-%Y"))

    # ==============================
    # PROBABILITAS
    # ==============================
    st.subheader("📈 Distribusi Probabilitas")

    kolom = st.columns(3)

    for col, kelas in zip(
        kolom,
        ["Naik", "Stabil", "Turun"]
    ):
        nilai = peluang.get(kelas, 0)

        col.metric(
            f"Peluang {kelas}",
            f"{nilai:.1%}"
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
        title="Perbandingan Peluang Setiap Kategori",
        yaxis_title="Probabilitas (%)",
        yaxis=dict(
            range=[
                0,
                max(
                    100,
                    max(peluang.values()) * 115
                )
            ]
        ),
        xaxis_title="Arah Perubahan Harga",
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=380,
        showlegend=False,
        margin=dict(t=65, b=40, l=30, r=30)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ==============================
    # INTERPRETASI
    # ==============================
    st.subheader("💡 Interpretasi Hasil")

    st.info(
        f"Berdasarkan hasil klasifikasi model, "
        f"komoditas **{komoditas}** pada pasar "
        f"**{pasar}** tanggal **{t:%d-%m-%Y}** "
        f"diprediksi memiliki arah harga **{hasil}** "
        f"dengan probabilitas sebesar **{probabilitas:.1%}**."
    )

    st.caption(
        "Catatan: Probabilitas merupakan tingkat keyakinan "
        "prediksi model terhadap masing-masing kelas, "
        "bukan jaminan perubahan harga aktual."
    )


# ==============================
# FOOTER
# ==============================
st.markdown("""
<div class="footer">
    PANGAN JABAR | Sistem Prediksi Arah Harga Pangan
    <br>
    Jawa Barat
</div>
""", unsafe_allow_html=True)