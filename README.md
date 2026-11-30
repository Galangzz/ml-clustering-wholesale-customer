# Segmentasi Pelanggan Grosir dengan Perbandingan Algoritma Clustering

Tugas mata kuliah Machine Learning: menerapkan dan membandingkan **K-Means**, **Agglomerative
Ward**, dan **DBSCAN** pada dataset **Wholesale Customers**, lalu menerjemahkan hasilnya menjadi
insight bisnis.

Seluruh kode analisis berada di satu notebook: [`main.ipynb`](main.ipynb). Tidak ada paket
`src/` atau skrip Python terpisah.

## Dataset

- **Nama:** Wholesale Customers
- **Sumber:** UCI Machine Learning Repository, ID 292
- **DOI:** [10.24432/C5030X](https://doi.org/10.24432/C5030X)
- **Lisensi:** CC BY 4.0
- **Ukuran:** 440 baris × 8 kolom
- **Fitur clustering:** `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicatessen`
- **Kolom pendukung:** `Channel` (1 = Horeca, 2 = Retail) dan `Region` (1 = Lisbon, 2 = Oporto,
  3 = Other). Keduanya hanya dipakai untuk interpretasi, bukan ground truth.

Notebook mengunduh CSV dari UCI jika `data/raw/wholesale_customers.csv` belum ada. Kolom asli
`Delicassen` dinormalkan menjadi `Delicatessen` saat data dimuat.

## Alur Analisis

| Tahap | Isi |
|---|---|
| E0 | EDA: statistik deskriptif, skewness, korelasi, distribusi Channel/Region |
| E1 | Perbandingan preprocessing `raw` vs `log1p`, keduanya di-`StandardScaler` |
| E2 | Tuning K-Means, `k = 2..10` |
| E3 | Tuning Agglomerative Ward, `k = 2..10` |
| E4 | Tuning DBSCAN, `minPts ∈ {4,5,6,8,10}` dan `eps` dari persentil k-distance |
| E5 | Head-to-head comparison dan perbandingan matched-k |
| E6 | Uji stabilitas K-Means pada 10 seed |
| E7 | Profiling cluster, penamaan segmen, dan alternatif robust `log1p` + K-Means k=3 |
| E8 | Visualisasi PCA, heatmap crosstab, dan `summary.json` |

Semua tabel disimpan ke `reports/results/` dan semua figur ke `reports/figures/`.

## Struktur Repo

```text
clustering/
├── data/raw/wholesale_customers.csv
├── main.ipynb
├── requirements.txt
├── reports/
│   ├── figures/          # 20 PNG
│   ├── results/          # tabel CSV/JSON
│   ├── laporan.md
│   └── laporan.pdf       # dihasilkan oleh sel terakhir notebook
├── docs/                 # lokal, gitignored, tidak di-commit
├── .gitignore
├── pyproject.toml
└── README.md
```

## Prasyarat

- Python 3.14 (sesuai `pyproject.toml` dan spec; versi 3.11+ tidak diuji)
- `pip`
- Untuk ekspor PDF: binary [`typst`](https://typst.app/) di `PATH`

## Setup Manual

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Dependensi utama: pandas, numpy, scipy, scikit-learn, matplotlib, seaborn, JupyterLab,
ipykernel, tabulate, dan pypandoc-binary. Versi di `requirements.txt` dipin ke environment yang
dipakai untuk laporan akhir (Python 3.14.10).

## Menjalankan Notebook

1. Aktifkan virtual environment.
2. Jalankan JupyterLab:

   ```bash
   jupyter lab
   ```

3. Buka `main.ipynb`, lalu **Run All** dari sel paling atas.
4. Notebook akan mengunduh data jika belum ada, menjalankan E0–E8, dan menulis artefak.

Alternatif: buka `main.ipynb` di VS Code dengan kernel `.venv`, lalu **Run All**.

## Output

- `reports/results/` — tabel hasil tuning, perbandingan, stabilitas, profil cluster, crosstab,
  dan `summary.json`.
- `reports/figures/` — histogram, boxplot, heatmap korelasi, dendrogram, k-distance, PCA, dan
  figur perbandingan.
- `reports/laporan.pdf` — laporan akhir bahasa Indonesia.

Catatan artefak: `raw_kmeans_alternative_*` adalah K-Means pada varian `raw` untuk $k=3$ dan
$k=4$, bukan alternatif `log1p`. Alternatif robust yang dibahas di laporan disimpan sebagai
`robust_log1p_kmeans_*`.

## Ekspor PDF

Sel terakhir `main.ipynb` mengekspor `reports/laporan.md` menjadi `reports/laporan.pdf` dengan
Pandoc + Typst:

```python
pypandoc.convert_file(
    "reports/laporan.md",
    "pdf",
    outputfile="reports/laporan.pdf",
    extra_args=[
        "--pdf-engine=typst",
        "--resource-path=reports",
        "--toc",
        "--toc-depth=1",
        "-V", "papersize=a4",
        "-V", "fontsize=10pt",
    ],
)
```

Jika `typst` tidak tersedia, sel hanya memberi pesan dan tidak menggagalkan Run All. Ekspor manual:

```bash
pandoc reports/laporan.md -o reports/laporan.pdf \
  --pdf-engine=typst --resource-path=reports --toc --toc-depth=1
```

Fallback tanpa Typst:

```bash
pandoc reports/laporan.md -o reports/laporan.docx --resource-path=reports
```

## Catatan Metodologis

- Tidak ada ground truth. `Channel` hanya proxy untuk validasi; ARI/NMI **tidak** dipakai memilih
  model.
- Aturan pemilihan utama: silhouette tertinggi dengan `n_clusters >= 2`. Aturan ini memilih
  Agglomerative k=2 pada data `raw`.
- Solusi tersebut memisahkan **6 pelanggan ekstrem** (434 vs 6), sehingga silhouette tinggi
  (0.7925) tetapi segmennya tidak seimbang. Laporan membahas keterbatasan ini secara eksplisit.
- Sebagai sensitivitas bisnis, notebook juga menjalankan **K-Means pada `log1p` dengan k=3**
  (145/212/83). Solusi ini silhouette-nya lebih rendah (0.2583), tetapi lebih seimbang,
  interpretable, dan lebih selaras dengan `Channel` (ARI 0.3456 vs 0.0226).
- `docs/` bersifat lokal dan tidak di-commit/di-push ke GitHub.

## Sitasi

Cardoso, M. (2013). *Wholesale customers* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5030X
