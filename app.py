import sys
import joblib
from pathlib import Path

import altair as alt
import holidays
import numpy as np
import pandas as pd
import streamlit as st

from xgboost import XGBClassifier
from sklearn.utils.class_weight import compute_sample_weight


# ============================================================
# 1. KONFIGURASI
# ============================================================

DIR = Path(__file__).parent

FILE_MODEL = "model_streamlit_jh.pkl"

FILE_DATA = {
    "Tradisional": "pihps_jabar_tradisional_raw_2023_2026.csv",
    "Modern": "pihps_jabar_modern_raw_2023_2026.csv"
}

HORIZONS = [1, 7, 14, 30, 60, 90]

KELAS = ["Naik", "Stabil", "Turun"]

WARNA = {
    "Naik": "#d9704f",
    "Stabil": "#2f8055",
    "Turun": "#4d7fb5"
}


# ============================================================
# 2. CLASS KUSTOM UNTUK MEMBACA PKL
# ============================================================

class XGBSeimbangHorizon(XGBClassifier):

    def fit(self, X, y, **kwargs):
        sample_weight = compute_sample_weight(class_weight="balanced", y=y)
        return super().fit(X, y, sample_weight=sample_weight, **kwargs)


class XGBSeimbang(XGBClassifier):

    def fit(self, X, y, **kwargs):
        kwargs["sample_weight"] = compute_sample_weight(
            class_weight="balanced", y=y
        )
        return super().fit(X, y, **kwargs)


class ModelBerbobot:

    def __init__(self, model, w, stabil):
        self.model = model
        self.w = w
        self.stabil = stabil

    def predict_proba(self, X):
        p = self.model.predict_proba(X).copy()
        p[:, self.stabil] *= self.w
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


sys.modules["__main__"].XGBSeimbangHorizon = XGBSeimbangHorizon
sys.modules["__main__"].XGBSeimbang = XGBSeimbang
sys.modules["__main__"].ModelBerbobot = ModelBerbobot


# ============================================================
# 3. LOAD MODEL
# ============================================================

@st.cache_resource
def muat_model():
    path = DIR / FILE_MODEL

    if not path.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {FILE_MODEL}")

    return joblib.load(path)


# ============================================================
# 4. LOAD DATA
# ============================================================

@st.cache_data
def muat_data(nama_file):
    df = pd.read_csv(DIR / nama_file)
    df.columns = df.columns.astype(str).str.strip()
    df["Date_Param"] = pd.to_datetime(df["Date_Param"], errors="coerce")

    kecil = {c.lower(): c for c in df.columns}

    if "komoditas" in kecil and "harga" in kecil:
        df = df[["Date_Param", kecil["komoditas"], kecil["harga"]]]
        df.columns = ["Date_Param", "komoditas", "harga"]

    else:
        abaikan = {
            "date_param", "sector", "pasar", "jenis_pasar",
            "market", "id", "no"
        }
        kolom_komoditas = [c for c in df.columns if c.lower() not in abaikan]
        df = df.melt(
            id_vars=["Date_Param"],
            value_vars=kolom_komoditas,
            var_name="komoditas",
            value_name="harga"
        )

    df["harga"] = pd.to_numeric(df["harga"], errors="coerce")
    df["komoditas"] = df["komoditas"].astype(str).str.strip()
    df = df.dropna(subset=["Date_Param", "komoditas", "harga"])
    df = df[df["harga"] > 0]

    return (
        df.groupby(["komoditas", "Date_Param"], as_index=False)["harga"]
        .mean()
        .sort_values("Date_Param")
        .reset_index(drop=True)
    )


# ============================================================
# 5. FITUR HARI LIBUR
# ============================================================

def buat_fitur_hari_besar(tanggal):
    tahun = range(tanggal.year - 1, tanggal.year + 2)

    kalender = holidays.country_holidays("ID", years=tahun, observed=True)

    daftar_libur = sorted(
        pd.Timestamp(t).normalize() for t in kalender.keys()
    )

    sebelum = min(
        ((d - tanggal).days for d in daftar_libur if d >= tanggal),
        default=365
    )

    sesudah = min(
        ((tanggal - d).days for d in daftar_libur if d < tanggal),
        default=365
    )

    return {
        "next_is_holiday": int(tanggal in daftar_libur),
        "next_days_before_holiday": min(sebelum, 365),
        "next_days_after_holiday": min(sesudah, 365),
        "next_holiday_window": int(sebelum <= 7 or sesudah <= 7)
    }


# ============================================================
# 6. MEMBENTUK FITUR PREDIKSI
# ============================================================

def buat_fitur(data, komoditas, tanggal_target):
    grup = data[data["komoditas"] == komoditas].sort_values("Date_Param")

    histori = grup[grup["Date_Param"] < tanggal_target].reset_index(drop=True)

    if len(histori) < 7:
        raise ValueError(
            "Riwayat harga sebelum tanggal prediksi "
            "belum cukup. Minimal 7 observasi."
        )

    harga = histori["harga"].to_numpy(dtype=float)
    harga_sekarang = harga[-1]
    tanggal_terakhir = pd.Timestamp(histori["Date_Param"].iloc[-1])

    fitur = {
        "komoditas": komoditas,
        "harga": harga_sekarang,
        "lag_1": harga[-2],
        "lag_2": harga[-3],
        "lag_3": harga[-4],
        "pct_change_1": (harga_sekarang / harga[-2] - 1) * 100,
        "pct_change_2": (harga_sekarang / harga[-3] - 1) * 100,
        "rolling_mean_3": np.mean(harga[-3:]),
        "rolling_mean_7": np.mean(harga[-7:]),
        "rolling_std_3": np.std(harga[-3:], ddof=1),
        "month": tanggal_target.month,
        "dayofweek": tanggal_target.dayofweek,
        "dayofyear": tanggal_target.dayofyear
    }

    fitur.update(buat_fitur_hari_besar(tanggal_target))

    return fitur, tanggal_terakhir


# ============================================================
# 7. MENGAMBIL MODEL BERDASARKAN HORIZON
# ============================================================

def ambil_item_model(bundle, pasar, horizon):
    models = bundle["models"]
    key_pasar = pasar.lower()

    if key_pasar not in models:
        raise KeyError(f"Model pasar {pasar} tidak ditemukan.")

    model_pasar = models[key_pasar]

    # Mengakomodasi key integer maupun string
    if horizon in model_pasar:
        return model_pasar[horizon]

    if str(horizon) in model_pasar:
        return model_pasar[str(horizon)]

    raise KeyError(f"Model horizon {horizon} hari tidak ditemukan.")


# ============================================================
# 8. PREDIKSI SATU HORIZON
# ============================================================

def prediksi_satu_model(bundle, pasar, horizon, fitur):
    item = ambil_item_model(bundle, pasar, horizon)

    model = item["model"]
    encoder = item["label_encoder"]
    fitur_model = item.get("features", bundle.get("features"))

    fitur_hilang = [f for f in fitur_model if f not in fitur]

    if fitur_hilang:
        raise ValueError(
            "Fitur tidak tersedia: " + ", ".join(fitur_hilang)
        )

    X = pd.DataFrame([fitur])[fitur_model]
    probabilitas = model.predict_proba(X)[0]

    hasil = {kelas: 0.0 for kelas in KELAS}

    for kelas, nilai in zip(encoder.classes_, probabilitas):
        hasil[str(kelas)] = float(nilai)

    return hasil


# ============================================================
# 9. PREDIKSI BERDASARKAN TANGGAL YANG DIPILIH
# ============================================================

def prediksi_tanggal(bundle, pasar, fitur, jarak_hari):
    if jarak_hari < 1:
        raise ValueError("Tanggal prediksi harus setelah data terakhir.")

    # Lebih dari 90 hari: pakai model horizon terjauh (perkiraan kasar)
    jarak_hari = min(jarak_hari, max(HORIZONS))

    # Cari dua horizon yang mengapit jarak hari
    horizon_bawah = max(h for h in HORIZONS if h <= jarak_hari)
    horizon_atas = min(h for h in HORIZONS if h >= jarak_hari)

    # Jika tepat pada horizon yang tersedia
    if horizon_bawah == horizon_atas:
        peluang = prediksi_satu_model(bundle, pasar, horizon_bawah, fitur)
        return peluang, [horizon_bawah], "Model langsung"

    # Prediksi dari kedua model terdekat
    p_bawah = prediksi_satu_model(bundle, pasar, horizon_bawah, fitur)
    p_atas = prediksi_satu_model(bundle, pasar, horizon_atas, fitur)

    # Bobot interpolasi berdasarkan jarak
    bobot_atas = (
        (jarak_hari - horizon_bawah) / (horizon_atas - horizon_bawah)
    )
    bobot_bawah = 1 - bobot_atas

    peluang = {
        kelas: bobot_bawah * p_bawah[kelas] + bobot_atas * p_atas[kelas]
        for kelas in KELAS
    }

    return (
        peluang,
        [horizon_bawah, horizon_atas],
        "Interpolasi probabilitas"
    )


# ============================================================
# 10. KARTU INFORMASI
# ============================================================

def kartu(label, nilai, warna="#1d2b24"):
    return (
        f'<div class="kartu">'
        f'<small>{label}</small>'
        f'<b style="color:{warna}">{nilai}</b>'
        f'</div>'
    )


# ============================================================
# 11. TAMPILAN APLIKASI
# ============================================================

st.set_page_config(
    page_title="Pangan Jabar",
    page_icon="🌾",
    layout="centered"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
html, body, .stApp, h1, h2, h3, p, label {
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.hero {
    background: linear-gradient(120deg,#173f33,#347553);
    color: #fff;
    border-radius: 14px;
    padding: 24px;
    margin-bottom: 16px;
}
.hero div { color: #fff; }
.kartu {
    background: #fff;
    border: 1px solid #dce7e0;
    border-radius: 12px;
    padding: 14px;
    text-align: center;
    margin-bottom: 12px;
}
.kartu small { display: block; color: #68766e; }
.kartu b { font-size: 1.4rem; }
.hasil {
    background: #fff;
    border: 1px solid #dce7e0;
    border-left: 5px solid;
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 14px;
}
.stButton button {
    background: #2f7d55;
    color: #fff;
    border: 0;
    border-radius: 9px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="hero">'
    '<div style="font-size:1.7rem;font-weight:800">🌾 PANGAN JABAR</div>'
    '<div style="font-size:1.15rem;font-weight:600;margin-top:12px">'
    'Prediksi Arah Harga Pangan</div>'
    '<div style="font-size:.85rem;margin-top:8px">'
    'Sistem prediksi arah perubahan harga komoditas pangan '
    'di wilayah Jawa Barat.</div>'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# 12. CEK FILE
# ============================================================

file_wajib = [FILE_MODEL, *FILE_DATA.values()]

kurang = [nama for nama in file_wajib if not (DIR / nama).exists()]

if kurang:
    st.error(
        "File berikut harus berada satu folder dengan app.py: "
        + ", ".join(kurang)
    )
    st.stop()


# ============================================================
# 13. LOAD MODEL DAN DATA
# ============================================================

try:
    bundle = muat_model()
    data = {pasar: muat_data(nama) for pasar, nama in FILE_DATA.items()}

except Exception as e:
    st.error(f"Gagal memuat model atau data: {e}")
    st.stop()


# ============================================================
# 14. INPUT PREDIKSI
# ============================================================

st.subheader("📋 Input Prediksi")

st.write("Tentukan jenis pasar, komoditas, dan tanggal prediksi.")

k1, k2 = st.columns(2)

pasar = k1.selectbox("Jenis Pasar", list(FILE_DATA.keys()))

komoditas = k2.selectbox(
    "Komoditas",
    sorted(data[pasar]["komoditas"].unique())
)

tanggal_terakhir = pd.Timestamp(
    data[pasar].loc[
        data[pasar]["komoditas"] == komoditas, "Date_Param"
    ].max()
)

tanggal = st.date_input(
    "Tanggal Prediksi",
    value=(tanggal_terakhir + pd.Timedelta(days=30)).date(),
    min_value=(tanggal_terakhir + pd.Timedelta(days=1)).date(),
    max_value=pd.Timestamp("2027-12-31").date(),
    format="DD/MM/YYYY"
)

tanggal_target = pd.Timestamp(tanggal)

jarak_hari = (tanggal_target - tanggal_terakhir).days


# ============================================================
# 15. GENERATE PREDIKSI
# ============================================================

if st.button("🔍 Generate Prediksi", use_container_width=True):

    try:
        fitur, _ = buat_fitur(data[pasar], komoditas, tanggal_target)

        peluang, _, _ = prediksi_tanggal(
            bundle, pasar, fitur, jarak_hari
        )

        # Ubah probabilitas menjadi persen
        peluang = {k: v * 100 for k, v in peluang.items()}

        hasil = max(peluang, key=peluang.get)

        tgl = tanggal_target.strftime("%d-%m-%Y")

        # Hasil prediksi
        st.divider()
        st.subheader("📊 Hasil Prediksi")

        warna_hasil = WARNA[hasil]

        st.markdown(
            f'<div class="hasil" style="border-left:5px solid {warna_hasil};">'
            '<div style="font-size:13px;color:#68766e;margin-bottom:8px;">'
            'HASIL PREDIKSI ARAH HARGA</div>'
            f'<div style="font-size:32px;font-weight:800;color:{warna_hasil};">'
            f'{hasil.upper()}</div>'
            '<div style="font-size:13px;color:#68766e;margin-top:8px;">'
            'Model memprediksi arah perubahan harga '
            f'dalam kategori {hasil.lower()}.</div>'
            '</div>',
            unsafe_allow_html=True
        )

        # Kartu informasi
        kolom = st.columns(3)

        informasi = [
            ("Komoditas", komoditas),
            ("Jenis Pasar", pasar),
            ("Tanggal", tgl)
        ]

        for kol, (label, nilai) in zip(kolom, informasi):
            kol.markdown(kartu(label, nilai), unsafe_allow_html=True)

        # Probabilitas
        st.subheader("📈 Distribusi Probabilitas")

        kolom = st.columns(3)

        for kol, kelas in zip(kolom, KELAS):
            kol.markdown(
                kartu(
                    f"Peluang {kelas}",
                    f"{peluang[kelas]:.1f}%",
                    WARNA[kelas]
                ),
                unsafe_allow_html=True
            )

        grafik = pd.DataFrame({
            "Arah": KELAS,
            "Probabilitas": [peluang[k] for k in KELAS]
        })

        grafik["Label"] = grafik["Probabilitas"].map("{:.1f}%".format)

        dasar = alt.Chart(grafik).encode(
            x=alt.X(
                "Arah:N",
                sort=KELAS,
                title="Arah Perubahan Harga",
                axis=alt.Axis(labelAngle=0)
            ),
            y=alt.Y(
                "Probabilitas:Q",
                scale=alt.Scale(domain=[0, 100]),
                title="Probabilitas (%)"
            )
        )

        batang = dasar.mark_bar().encode(
            color=alt.Color(
                "Arah:N",
                legend=None,
                scale=alt.Scale(
                    domain=KELAS,
                    range=[WARNA[k] for k in KELAS]
                )
            )
        )

        teks = dasar.mark_text(dy=-8).encode(text="Label:N")

        st.altair_chart(
            (batang + teks).properties(
                title="Perbandingan Peluang Setiap Kategori",
                height=280
            ),
            use_container_width=True
        )

        # Ringkasan
        st.info(
            f"**💡 Ringkasan Analisis Prediksi**\n\n"
            f"Berdasarkan hasil klasifikasi model, komoditas "
            f"**{komoditas}** pada pasar **{pasar}** "
            f"tanggal **{tgl}** diprediksi memiliki arah perubahan "
            f"harga **{hasil.upper()}** dengan probabilitas "
            f"sebesar **{peluang[hasil]:.1f}%**.\n\n"
            f"Prediksi menggunakan model ensemble Random Forest "
            f"dan XGBoost.\n\n"
            f"Catatan: Probabilitas merupakan keluaran model, "
            f"bukan jaminan perubahan harga aktual."
        )

    except Exception as e:
        st.error(f"Terjadi kesalahan saat melakukan prediksi: {e}")
        st.exception(e)