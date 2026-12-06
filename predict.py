from pathlib import Path
import argparse
import sys

import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model_tfidf_linearsvc.joblib"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}\n"
            "Jalankan training terlebih dahulu dengan: python -u main.py train"
        )
    return joblib.load(MODEL_PATH)


def predict_text(model, text):
    text = text.strip()
    if len(text) < 30:
        raise ValueError("Teks terlalu pendek. Masukkan minimal 30 karakter agar pengujian lebih bermakna.")

    prediction = model.predict([text])[0]

    print("\n========== HASIL PREDIKSI ==========")
    print(f"Kategori: {prediction}")
    print("Model   : TF-IDF + LinearSVC")
    print("Catatan : Prediksi model, bukan verifikasi kebenaran isi berita.")
    print("====================================")


def main():
    parser = argparse.ArgumentParser(
        description="Prediksi kategori berita menggunakan model TF-IDF + LinearSVC."
    )
    parser.add_argument(
        "teks",
        nargs="?",
        help="Teks berita yang akan diklasifikasikan. Jika dikosongkan, program akan meminta input."
    )
    args = parser.parse_args()

    try:
        model = load_model()
        text = args.teks

        if not text:
            print("Masukkan teks berita yang ingin diklasifikasikan.")
            print("Tekan Enter pada baris kosong untuk mengakhiri input.\n")
            lines = []
            while True:
                try:
                    line = input()
                except EOFError:
                    break
                if not line.strip():
                    if lines:
                        break
                    continue
                lines.append(line)
            text = " ".join(lines)

        if not text or not text.strip():
            print("Tidak ada teks yang dimasukkan.")
            sys.exit(1)

        predict_text(model, text)

    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)
    except Exception as exc:
        print(f"[ERROR] Gagal menjalankan prediksi: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
