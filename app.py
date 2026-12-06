from pathlib import Path
from datetime import datetime
import html

import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# ============================================================
# KONFIGURASI DAN LOKASI FILE
# ============================================================
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model_tfidf_linearsvc.joblib"
DATA_PATH = ROOT / "data" / "dataset_final.csv"
EVAL_PATH = ROOT / "logs" / "hasil_prediksi.csv"
HISTORY_PATH = ROOT / "data" / "riwayat_prediksi.csv"

CATEGORIES = ["olahraga", "politik", "ekonomi", "kesehatan"]
CATEGORY_LABELS = {
    "olahraga": "Olahraga",
    "politik": "Politik",
    "ekonomi": "Ekonomi",
    "kesehatan": "Kesehatan",
}
CATEGORY_ICONS = {
    "olahraga": "⚽",
    "politik": "🏛️",
    "ekonomi": "📈",
    "kesehatan": "🩺",
}

st.set_page_config(
    page_title="NewsClassify | Text Mining",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# TAMPILAN MODERN
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
          radial-gradient(circle at 85% 0%, rgba(59,130,246,.10), transparent 26%),
          #f6f8fc;
    }

    [data-testid="stSidebar"] {
        background: #101b35;
        border-right: 1px solid rgba(255,255,255,.08);
    }

    [data-testid="stSidebar"] * {
        color: #e8eefc !important;
    }

    .brand {
        font-size: 1.35rem;
        font-weight: 800;
        color: white;
        letter-spacing: -.5px;
        padding: .4rem 0 .15rem 0;
    }

    .brand-sub {
        color: #a8b7d8;
        font-size: .78rem;
        margin-bottom: 1.5rem;
    }

    .hero {
        background: linear-gradient(120deg, #172b55 0%, #2456a6 58%, #3478d4 100%);
        padding: 1.65rem 1.8rem;
        border-radius: 22px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 12px 30px rgba(31,75,145,.16);
    }

    .hero h1 {
        color: white;
        font-size: 2rem;
        line-height: 1.15;
        margin: 0 0 .45rem 0;
        font-weight: 800;
    }

    .hero p {
        color: #dce9ff;
        margin: 0;
        font-size: .95rem;
    }

    .eyebrow {
        color: #a9c9ff;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        margin-bottom: .55rem;
    }

    .metric-card {
        background: white;
        border: 1px solid #e7ecf5;
        border-radius: 17px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 5px 18px rgba(25,45,85,.045);
        min-height: 112px;
    }

    .metric-label {
        color: #6b7890;
        font-size: .82rem;
        font-weight: 600;
    }

    .metric-value {
        color: #172b55;
        font-size: 1.8rem;
        font-weight: 800;
        margin-top: .25rem;
    }

    .metric-note {
        color: #8995a9;
        font-size: .73rem;
        margin-top: .05rem;
    }

    .section-title {
        color: #172b55;
        font-size: 1.12rem;
        font-weight: 800;
        margin: .7rem 0 .75rem 0;
    }

    .result-panel {
        background: white;
        border: 1px solid #dfe8f6;
        border-radius: 20px;
        padding: 1.35rem;
        box-shadow: 0 8px 25px rgba(25,45,85,.06);
    }

    .result-kicker {
        color: #72809a;
        font-size: .78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .result-category {
        color: #17458d;
        font-size: 2rem;
        font-weight: 800;
        margin: .35rem 0;
    }

    .muted {
        color: #71809a;
        font-size: .85rem;
    }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #2456a6, #3478d4);
        border: 0;
        border-radius: 11px;
        min-height: 2.8rem;
        font-weight: 700;
    }

    div.stButton > button {
        border-radius: 10px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #e5eaf3;
        border-radius: 12px;
        overflow: hidden;
    }

    .footer {
        color: #8a96aa;
        font-size: .75rem;
        text-align: center;
        padding: 1.5rem 0 .5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)



# ============================================================
# LOAD RESOURCE: MODEL TIDAK DILATIH ULANG
# ============================================================
@st.cache_resource(show_spinner="Memuat model klasifikasi...")
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_dataset():
    if not DATA_PATH.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_evaluation():
    if not EVAL_PATH.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(EVAL_PATH, encoding="utf-8-sig")
        required = {"aktual", "prediksi"}
        if required.issubset(df.columns):
            df = df.dropna(subset=["aktual", "prediksi"])
            df["aktual"] = df["aktual"].astype(str).str.lower().str.strip()
            df["prediksi"] = df["prediksi"].astype(str).str.lower().str.strip()
            return df[df["aktual"].isin(CATEGORIES) & df["prediksi"].isin(CATEGORIES)]
    except Exception:
        pass
    return pd.DataFrame()


model = load_model()
dataset = load_dataset()
evaluation = load_evaluation()

def load_history():
    """Membaca riwayat prediksi dari CSV agar tetap ada setelah aplikasi ditutup."""
    columns = ["waktu", "kategori", "teks"]
    if not HISTORY_PATH.exists():
        return []
    try:
        df = pd.read_csv(HISTORY_PATH, encoding="utf-8-sig", dtype=str).fillna("")
        if not set(columns).issubset(df.columns):
            return []
        return df[columns].to_dict(orient="records")
    except (OSError, pd.errors.ParserError, UnicodeError):
        return []


def save_history(records):
    """Menyimpan seluruh riwayat prediksi ke data/riwayat_prediksi.csv."""
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records, columns=["waktu", "kategori", "teks"])
    df.to_csv(HISTORY_PATH, index=False, encoding="utf-8-sig")


if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = load_history()


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown('<div class="brand">📰 NewsClassify</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">Text Mining • Liputan6 2025</div>', unsafe_allow_html=True)
    page = st.radio(
        "NAVIGASI",
        ["Dashboard", "Klasifikasi Berita", "Evaluasi Model", "Riwayat Prediksi"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.caption("MODEL")
    st.markdown("**TF-IDF + LinearSVC**")
    st.caption("Empat kategori berita Indonesia")
    st.markdown("---")
    if model is None:
        st.error("File model belum ditemukan.")


# ============================================================
# HELPER
# ============================================================
def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{html.escape(str(label))}</div>
          <div class="metric-value">{html.escape(str(value))}</div>
          <div class="metric-note">{html.escape(str(note))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero(title, subtitle, eyebrow="NEWSCLASSIFY • TEXT MINING"):
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">{html.escape(eyebrow)}</div>
          <h1>{html.escape(title)}</h1>
          <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def require_model():
    if model is None:
        st.error(
            "Model tidak ditemukan. Pastikan file "
            "`models/model_tfidf_linearsvc.joblib` tersedia di folder proyek."
        )
        st.stop()


# ============================================================
# HALAMAN: DASHBOARD
# ============================================================
if page == "Dashboard":
    hero(
        "Klasifikasi Berita Indonesia",
        "Klasifikasikan teks berita secara otomatis menggunakan pendekatan Machine Learning.",
    )

    total_articles = len(dataset) if not dataset.empty else 0
    if not dataset.empty and "kategori" in dataset.columns:
        counts = (
            dataset["kategori"].astype(str).str.lower().str.strip()
            .value_counts()
            .reindex(CATEGORIES, fill_value=0)
        )
    else:
        counts = pd.Series(0, index=CATEGORIES)

    accuracy = accuracy_score(evaluation["aktual"], evaluation["prediksi"]) if not evaluation.empty else None

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total artikel", f"{total_articles:,}" if total_articles else "—", "Dataset final")
    with c2:
        metric_card("Kategori", "4", "Olahraga, politik, ekonomi, kesehatan")
    with c3:
        metric_card("Akurasi evaluasi", f"{accuracy*100:.1f}%" if accuracy is not None else "—", "Dari file hasil_prediksi.csv")
    with c4:
        metric_card("Total prediksi", len(st.session_state.prediction_history), "Riwayat tersimpan di CSV")

    st.markdown('<div class="section-title">Distribusi artikel per kategori</div>', unsafe_allow_html=True)
    if total_articles and counts.sum() > 0:
        chart_df = counts.rename_axis("Kategori").reset_index(name="Jumlah artikel")
        chart_df["Kategori"] = chart_df["Kategori"].map(CATEGORY_LABELS)
        st.bar_chart(chart_df.set_index("Kategori"), height=280)
        st.dataframe(chart_df, use_container_width=True, hide_index=True)
    else:
        st.info("Dataset belum ditemukan. Letakkan dataset_final.csv di folder data/ untuk menampilkan distribusi.")

    st.markdown('<div class="section-title">Alur penggunaan</div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a:
        st.markdown("**01 · Masukkan teks**")
        st.caption("Tempelkan judul atau isi berita yang ingin diuji.")
    with b:
        st.markdown("**02 · Jalankan klasifikasi**")
        st.caption("Model TF-IDF + LinearSVC memprediksi kategori berita.")
    with c:
        st.markdown("**03 · Tinjau hasil**")
        st.caption("Hasil tersimpan pada riwayat selama sesi aplikasi aktif.")


# ============================================================
# HALAMAN: KLASIFIKASI BERITA
# ============================================================
elif page == "Klasifikasi Berita":
    hero(
        "Klasifikasi Berita",
        "Masukkan teks berita, lalu biarkan model memprediksi kategorinya.",
    )
    require_model()

    left, right = st.columns([1.35, 0.8], gap="large")
    with left:
        st.markdown('<div class="section-title">Teks berita</div>', unsafe_allow_html=True)
        text_input = st.text_area(
            "Teks yang akan diklasifikasikan",
            height=230,
            placeholder="Contoh: Pemerintah mengumumkan kebijakan baru untuk menjaga stabilitas harga bahan pokok...",
            label_visibility="collapsed",
        )
        classify = st.button("✨  Klasifikasikan Berita", type="primary", use_container_width=True)

        if classify:
            cleaned = text_input.strip()
            if len(cleaned) < 15:
                st.warning("Masukkan teks berita yang lebih lengkap (minimal 15 karakter).")
            else:
                try:
                    prediction = str(model.predict([cleaned])[0]).lower().strip()
                    if prediction not in CATEGORY_LABELS:
                        st.warning(f"Model menghasilkan label: {prediction}")
                        display_prediction = prediction.title()
                    else:
                        display_prediction = CATEGORY_LABELS[prediction]

                    record = {
                        "waktu": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                        "kategori": prediction,
                        "teks": cleaned,
                    }
                    st.session_state.prediction_history.insert(0, record)
                    save_history(st.session_state.prediction_history)
                    st.session_state.last_prediction = record
                except Exception as exc:
                    st.error(f"Gagal melakukan prediksi: {exc}")

        last = st.session_state.get("last_prediction")
        if last:
            st.markdown('<div class="section-title">Hasil prediksi terakhir</div>', unsafe_allow_html=True)
            category = last["kategori"]
            label = CATEGORY_LABELS.get(category, category.title())
            icon = CATEGORY_ICONS.get(category, "📰")
            st.markdown(
                f"""
                <div class="result-panel">
                  <div class="result-kicker">Kategori terdeteksi</div>
                  <div class="result-category">{icon} {html.escape(label)}</div>
                  <div class="muted">Metode: TF-IDF + LinearSVC</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption("Hasil merupakan prediksi model, bukan verifikasi kebenaran isi berita.")

    with right:
        st.markdown('<div class="section-title">Kategori yang dikenali</div>', unsafe_allow_html=True)
        for cat in CATEGORIES:
            st.markdown(f"**{CATEGORY_ICONS[cat]} {CATEGORY_LABELS[cat]}**")
        st.markdown("---")
        st.info(
            "Tips: gunakan teks berita yang relevan dan cukup informatif. "
            "Model tidak menampilkan probabilitas keyakinan karena LinearSVC "
            "tidak menghasilkan probabilitas terkalibrasi secara langsung."
        )


# ============================================================
# HALAMAN: EVALUASI MODEL
# ============================================================
elif page == "Evaluasi Model":
    hero(
        "Evaluasi Model",
        "Ringkasan performa model berdasarkan hasil pengujian yang tersimpan.",
    )

    if evaluation.empty:
        st.warning(
            "File evaluasi belum ditemukan atau tidak memiliki kolom aktual dan prediksi. "
            "Pastikan `logs/hasil_prediksi.csv` tersedia."
        )
    else:
        y_true = evaluation["aktual"]
        y_pred = evaluation["prediksi"]
        acc = accuracy_score(y_true, y_pred)
        report = classification_report(
            y_true,
            y_pred,
            labels=CATEGORIES,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_true, y_pred, labels=CATEGORIES)

        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Akurasi", f"{acc*100:.1f}%", "Proporsi prediksi benar")
        with c2:
            metric_card("Data pengujian", len(evaluation), "Jumlah sampel evaluasi")
        with c3:
            metric_card("Kategori", len(CATEGORIES), "Kelas klasifikasi")

        st.markdown('<div class="section-title">Classification report</div>', unsafe_allow_html=True)
        rows = []
        for cat in CATEGORIES:
            r = report.get(cat, {})
            rows.append({
                "Kategori": CATEGORY_LABELS[cat],
                "Precision": round(r.get("precision", 0), 3),
                "Recall": round(r.get("recall", 0), 3),
                "F1-score": round(r.get("f1-score", 0), 3),
                "Support": int(r.get("support", 0)),
            })
        rows.append({
            "Kategori": "Macro avg",
            "Precision": round(report["macro avg"]["precision"], 3),
            "Recall": round(report["macro avg"]["recall"], 3),
            "F1-score": round(report["macro avg"]["f1-score"], 3),
            "Support": int(report["macro avg"]["support"]),
        })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.markdown('<div class="section-title">Confusion matrix</div>', unsafe_allow_html=True)
        cm_df = pd.DataFrame(
            cm,
            index=[CATEGORY_LABELS[x] for x in CATEGORIES],
            columns=[CATEGORY_LABELS[x] for x in CATEGORIES],
        )
        st.caption("Baris menunjukkan kategori aktual, kolom menunjukkan hasil prediksi.")
        st.dataframe(cm_df, use_container_width=True)

        # st.markdown('<div class="section-title">Catatan evaluasi</div>', unsafe_allow_html=True)
        # st.info(
        #     "Nilai evaluasi dihitung dari logs/hasil_prediksi.csv yang dihasilkan saat training. "
        #     "Akurasi pengujian tidak menjamin semua berita baru akan diklasifikasikan dengan benar."
        # )
 

# ============================================================
# HALAMAN: RIWAYAT PREDIKSI
# ============================================================
elif page == "Riwayat Prediksi":
    hero(
        "Riwayat Prediksi",
        "Lihat kembali teks dan kategori hasil klasifikasi yang tersimpan secara permanen di file CSV.",
    )
    history = st.session_state.prediction_history

    if not history:
        st.info("Belum ada riwayat prediksi. Buka menu Klasifikasi Berita untuk memulai.")
    else:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown(f"**{len(history)} prediksi** tersimpan")
        with c2:
            if st.button("Hapus riwayat", use_container_width=True):
                st.session_state.prediction_history = []
                st.session_state.pop("last_prediction", None)
                save_history([])
                st.rerun()

        history_df = pd.DataFrame(history)
        history_df["kategori"] = history_df["kategori"].map(
            lambda x: CATEGORY_LABELS.get(x, str(x).title())
        )
        history_df = history_df.rename(columns={
            "waktu": "Waktu",
            "kategori": "Kategori",
            "teks": "Teks berita",
        })
        st.dataframe(history_df, use_container_width=True, hide_index=True)

        csv = history_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ Unduh riwayat (CSV)",
            data=csv,
            file_name="riwayat_prediksi.csv",
            mime="text/csv",
        )
        st.caption("Riwayat disimpan di data/riwayat_prediksi.csv dan tetap tersedia setelah Streamlit ditutup, selama file tersebut tidak dihapus.")


st.markdown(
    '<div class="footer">NewsClassify · Proyek Akhir Text Mining · TF-IDF + LinearSVC</div>',
    unsafe_allow_html=True,
)
