import streamlit as st
import pandas as pd
import joblib
import warnings
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from datetime import datetime
from sklearn.metrics import ConfusionMatrixDisplay

warnings.filterwarnings("ignore")

# ================= LOAD CSS =================
def load_css():
    with open("assets/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Prediksi Penyakit Jantung",
    page_icon="🫀",
    layout="centered"
)

load_css()

# ================= LOAD MODEL, METRICS & CM =================
model, fs = joblib.load("models/naive_bayes.pkl")
metrics = joblib.load("models/metrics.pkl")
cm = np.load("models/confusion_matrix.npy")

# ================= HEADER =================
st.title("🫀 Sistem Prediksi Risiko Penyakit Jantung")
st.write("Sistem Pendukung Keputusan Klinis Berbasis Naive Bayes")
st.markdown("---")

# ================= TAB NAVIGASI (4 TAB) =================
tab_prediksi, tab_eval, tab_cm, tab_riwayat = st.tabs([
    "🫀 Prediksi Pasien",
    "📊 Evaluasi Model",
    "🧮 Confusion Matrix",
    "🗂️ Riwayat Prediksi Pasien"
])

# =========================================================
# ================= TAB 1: PREDIKSI PASIEN =================
# =========================================================
with tab_prediksi:

    if "history" not in st.session_state:
        st.session_state.history = []

    # ================= FUNGSI REKOMENDASI =================
    def get_recommendation(prob_risk):
        if prob_risk < 40:
            zone = "🟢 Risiko Rendah"
            recs = [
                "Pertahankan pola makan sehat dan seimbang",
                "Olahraga rutin minimal 150 menit per minggu",
                "Hindari merokok dan alkohol berlebihan",
                "Lakukan pemeriksaan kesehatan berkala"
            ]
        elif prob_risk < 70:
            zone = "🟡 Risiko Sedang"
            recs = [
                "Kurangi makanan tinggi lemak dan kolesterol",
                "Tingkatkan aktivitas fisik",
                "Kontrol tekanan darah dan kolesterol secara rutin",
                "Kelola stres dan kualitas tidur",
                "Konsultasi tenaga kesehatan"
            ]
        else:
            zone = "🔴 Risiko Tinggi"
            recs = [
                "Segera konsultasi dokter spesialis jantung",
                "Batasi konsumsi garam, gula, dan lemak",
                "Hentikan kebiasaan merokok dan alkohol",
                "Pantau tekanan darah secara rutin",
                "Ikuti pemeriksaan lanjutan medis"
            ]
        return zone, recs

    # ================= GAUGE CHART =================
    def plot_gauge(prob):
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.set_aspect("equal")
        ax.axis("off")

        zones = [(0, 40, "green"), (40, 70, "gold"), (70, 100, "red")]
        start = 180

        for low, high, color in zones:
            angle = (high - low) * 180 / 100
            wedge = patches.Wedge(
                (0, 0), 1, start - angle, start,
                facecolor=color, edgecolor="white"
            )
            ax.add_patch(wedge)
            start -= angle

        needle_angle = 180 - (prob * 180 / 100)
        ax.plot(
            [0, np.cos(np.radians(needle_angle))],
            [0, np.sin(np.radians(needle_angle))],
            linewidth=3, color="black"
        )

        ax.text(0, -0.2, f"{prob:.1f}%", ha="center",
                fontsize=14, fontweight="bold")
        ax.set_title("Gauge Risiko Penyakit Jantung")
        return fig

    # ================= PIE CHART =================
    def plot_pie(prob_sehat, prob_sakit):
        fig, ax = plt.subplots()
        ax.pie(
            [prob_sehat, prob_sakit],
            labels=["Sehat", "Penyakit Jantung"],
            autopct="%1.1f%%",
            startangle=90
        )
        ax.axis("equal")
        ax.set_title("Distribusi Probabilitas Prediksi")
        return fig

    # ================= INPUT MEDIS =================
    st.subheader("📋 Data Pasien")

    age = st.number_input("Usia (tahun)", 18, 100, 50)
    sex = st.selectbox("Jenis Kelamin", [0, 1],
                       format_func=lambda x: "Perempuan" if x == 0 else "Laki-laki")
    cp = st.selectbox("Tipe Nyeri Dada", [0, 1, 2, 3])
    trestbps = st.number_input("Tekanan Darah Istirahat (mmHg)", 80, 200, 120)
    chol = st.number_input("Kolesterol Serum (mg/dl)", 100, 400, 200)
    fbs = st.selectbox("Gula Darah Puasa > 120 mg/dl", [0, 1],
                       format_func=lambda x: "Tidak" if x == 0 else "Ya")
    restecg = st.selectbox("Hasil EKG", [0, 1, 2])
    thalach = st.number_input("Detak Jantung Maksimum (bpm)", 60, 220, 150)
    exang = st.selectbox("Nyeri Dada Saat Olahraga", [0, 1],
                         format_func=lambda x: "Tidak" if x == 0 else "Ya")
    oldpeak = st.number_input("Oldpeak (Depresi ST)", 0.0, 6.0, 1.0)
    slope = st.selectbox("Slope ST Segment", [0, 1, 2])
    ca = st.selectbox("Jumlah Pembuluh Besar (0–3)", [0, 1, 2, 3])
    thal = st.selectbox("Status Thal", [0, 1, 2, 3])

    # ================= PREDIKSI =================
    if st.button("🔍 Prediksi Risiko"):
        df = pd.DataFrame([{
            "age": age, "sex": sex, "cp": cp,
            "trestbps": trestbps, "chol": chol,
            "fbs": fbs, "restecg": restecg,
            "thalach": thalach, "exang": exang,
            "oldpeak": oldpeak, "slope": slope,
            "ca": ca, "thal": thal
        }])

        df_fs = fs.transform(df)
        pred = model.predict(df_fs)[0]
        proba = model.predict_proba(df_fs)[0]

        prob_sehat = proba[0] * 100
        prob_sakit = proba[1] * 100

        st.subheader("📊 Hasil Prediksi")
        c1, c2 = st.columns(2)
        c1.metric("Risiko Penyakit Jantung", f"{prob_sakit:.2f}%")
        c2.metric("Probabilitas Sehat", f"{prob_sehat:.2f}%")

        st.subheader("⏱️ Gauge Risiko")
        st.pyplot(plot_gauge(prob_sakit))

        st.subheader("🥧 Probabilitas Prediksi")
        st.pyplot(plot_pie(prob_sehat, prob_sakit))

        zone, recs = get_recommendation(prob_sakit)
        st.subheader("🩺 Zona Risiko & Rekomendasi")
        st.write(f"**Zona Risiko:** {zone}")
        for r in recs:
            st.write("•", r)

        st.session_state.history.append({
            "Waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Usia": age,
            "Risiko (%)": round(prob_sakit, 2),
            "Zona": zone,
            "Hasil": "Penyakit Jantung" if pred == 1 else "Sehat"
        })

# =========================================================
# ================= TAB 2: EVALUASI MODEL =================
# =========================================================
with tab_eval:
    st.subheader("📊 Evaluasi Model")
    st.metric("Akurasi", f"{metrics['accuracy']*100:.2f}%")
    st.metric("Presisi", f"{metrics['precision']*100:.2f}%")
    st.metric("Recall", f"{metrics['recall']*100:.2f}%")
    st.metric("F1-Score", f"{metrics['f1']*100:.2f}%")

# =========================================================
# ================= TAB 3: CONFUSION MATRIX =================
# =========================================================
with tab_cm:
    st.subheader("🧮 Confusion Matrix Model")
    fig_cm, ax_cm = plt.subplots()
    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Sehat", "Penyakit Jantung"]
    ).plot(ax=ax_cm, cmap="Blues", values_format="d")
    st.pyplot(fig_cm)

# =========================================================
# =========== TAB 4: RIWAYAT PREDIKSI PASIEN ===============
# =========================================================
with tab_riwayat:

    st.subheader("🗂️ Riwayat Prediksi Pasien")

    if not st.session_state.history:
        st.info("Belum ada riwayat prediksi.")
    else:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True)

        if len(history_df) >= 2:
            history_df["Waktu"] = pd.to_datetime(history_df["Waktu"])
            fig, ax = plt.subplots(figsize=(8, 4))

            ax.axhspan(0, 40, facecolor="#A8E6CF", alpha=0.5, label="🟢 Rendah (0–40%)")
            ax.axhspan(40, 70, facecolor="#FFD3B6", alpha=0.5, label="🟡 Sedang (40–70%)")
            ax.axhspan(70, 100, facecolor="#FF8B94", alpha=0.5, label="🔴 Tinggi (70–100%)")

            ax.plot(history_df["Waktu"], history_df["Risiko (%)"],
                    color="gray", linestyle="--", linewidth=2, alpha=0.7)

            for _, row in history_df.iterrows():
                if row["Risiko (%)"] < 40:
                    c = "green"
                elif row["Risiko (%)"] < 70:
                    c = "orange"
                else:
                    c = "red"

                ax.scatter(row["Waktu"], row["Risiko (%)"], color=c, s=80, zorder=3)

            ax.set_ylim(0, 100)
            ax.set_xlabel("Waktu Prediksi")
            ax.set_ylabel("Risiko Penyakit Jantung (%)")
            ax.set_title("📈 Tren Risiko Penyakit Jantung Pasien")
            plt.xticks(rotation=45)
            ax.legend(loc="upper left")

            st.pyplot(fig)

        if st.button("🗑️ Hapus Riwayat"):
            st.session_state.history = []
            st.success("Riwayat prediksi berhasil dihapus.")
