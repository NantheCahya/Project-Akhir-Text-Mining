
import matplotlib

# Menggunakan backend Agg agar tidak membutuhkan Tkinter
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# CONFUSION MATRIX HASIL EVALUASI LINEARSVC
# ==========================================

cm = np.array([
    [20, 0, 0, 0],
    [0, 19, 1, 0],
    [0, 0, 20, 0],
    [1, 2, 0, 17]
])

# Urutan label sesuai hasil program training
labels = [
    'Olahraga',
    'Politik',
    'Ekonomi',
    'Kesehatan'
]

# ==========================================
# MEMBUAT VISUALISASI
# ==========================================

fig, ax = plt.subplots(figsize=(8, 6))

# Membuat heatmap
image = ax.imshow(cm, cmap='Blues')

# Memberikan label sumbu
ax.set_xticks(np.arange(len(labels)))
ax.set_yticks(np.arange(len(labels)))

ax.set_xticklabels(labels)
ax.set_yticklabels(labels)

ax.set_xlabel('Prediksi', fontsize=12)
ax.set_ylabel('Aktual', fontsize=12)

ax.set_title(
    'Confusion Matrix Model LinearSVC',
    fontsize=14,
    fontweight='bold',
    pad=15
)

# Menampilkan nilai pada setiap kotak
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha='center',
            va='center',
            color='black',
            fontsize=13,
            fontweight='bold'
        )

# Menambahkan colorbar
fig.colorbar(image, ax=ax, label='Jumlah Data')

# Merapikan tampilan
plt.tight_layout()

# Menyimpan gambar dengan resolusi tinggi
nama_file = 'confusion_matrix.png'

plt.savefig(
    nama_file,
    dpi=300,
    bbox_inches='tight',
    facecolor='white'
)

# Menutup figure
plt.close(fig)

print("======================================")
print("CONFUSION MATRIX BERHASIL DIBUAT")
print("======================================")
print(f"File tersimpan: {nama_file}")
print("Resolusi: 300 DPI")
print("Format: PNG")
