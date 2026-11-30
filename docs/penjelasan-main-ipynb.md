# Penjelasan Rinci `main.ipynb`

> Dokumen ini menjelaskan isi, alur, keputusan desain, dan artefak dari notebook
> `main.ipynb` pada proyek segmentasi pelanggan grosir. Dokumen bersifat lokal
> (folder `docs/` di-ignore oleh Git) dan disusun berdasarkan notebook versi
> 67 sel (55 sel kode dan 12 sel markdown) serta artefak di `reports/results/`
> dan `reports/figures/`.
>
> Nilai numerik ditulis dengan titik desimal agar konsisten dengan CSV/JSON
> hasil notebook. Pembulatan di teks kadang berbeda dari CSV karena CSV
> menyimpan presisi penuh.

## 1. Ringkasan

Notebook menjalankan satu eksperimen clustering end-to-end pada dataset
**Wholesale Customers** (UCI Machine Learning Repository, ID 292). Dataset
berisi 440 pelanggan grosir dengan 6 fitur belanja tahunan:

- `Fresh`
- `Milk`
- `Grocery`
- `Frozen`
- `Detergents_Paper`
- `Delicatessen`

Dua kolom pendukung, `Channel` (1 = Horeca, 2 = Retail) dan `Region`
(1 = Lisbon, 2 = Oporto, 3 = Other), **tidak** dipakai sebagai fitur
clustering. Keduanya hanya dipakai untuk interpretasi dan validasi proxy.

Tiga algoritma dibandingkan:

1. **K-Means** dengan `k = 2..10`, `n_init=20`, `max_iter=300`, `random_state=42`.
2. **Agglomerative Ward** dengan `k = 2..10`, `linkage="ward"`, `metric="euclidean"`.
3. **DBSCAN** dengan grid `minPts` dan `eps` dari persentil k-distance.

### 1.1 Hasil utama

| Tahap | Hasil |
|---|---|
| Varian preprocessing terpilih | `raw` (mean best silhouette 0.703075 vs `log1p` 0.274412) |
| K-Means terbaik | `k=2`, silhouette 0.613694, ukuran cluster 36/404 |
| Agglomerative terbaik | `k=2`, silhouette 0.792457, ukuran cluster 434/6 |
| DBSCAN terpilih | `minPts=4`, `eps=0.793561`, 2 cluster + 66 noise (15%) |
| Solusi final menurut aturan silhouette | **Agglomerative k=2**, silhouette 0.792457 |
| Alternatif bisnis | **K-Means log1p k=3**, silhouette 0.258278, ukuran 145/212/83 |
| Stabilitas K-Means | silhouette 0.583077 ± 0.018605 pada 10 seed |

### 1.2 Inti trade-off

Aturan pemilihan utama memakai **silhouette tertinggi** dengan syarat minimal
2 cluster. Aturan ini memilih Agglomerative `k=2` pada data `raw`. Solusi
tersebut memiliki silhouette tinggi karena memisahkan **6 pelanggan ekstrem**
dari 434 pelanggan lain. Segmentasi ini secara matematis valid, tetapi tidak
seimbang dan sulit ditindaklanjuti sebagai strategi bisnis.

Karena itu notebook menambahkan **analisis sensitivitas** berupa K-Means pada
data `log1p` dengan `k=3`. Hasilnya tiga segmen yang lebih seimbang
(145/212/83) dan lebih selaras dengan `Channel` (ARI 0.345640), tetapi
silhouette-nya lebih rendah (0.258278). Analisis ini bersifat alternatif
bisnis, **bukan** pengganti aturan pemilihan utama.

## 2. Peta Alur Notebook

Alur besar notebook:

```text
data/raw/wholesale_customers.csv
        |
        v
load_data + validate_data
        |
        v
E0  EDA
        |
        v
E1  Perbandingan preprocessing (raw vs log1p)
        |  selected_variant = raw
        |
        +----------------+----------------+
        |                |                |
        v                v                v
E2 K-Means        E3 Agglomerative   E4 DBSCAN
   tuning            tuning            tuning
        |                |                |
        +----------------+----------------+
        |
        v
E5  Head-to-head comparison + matched-k + duplicate sensitivity
        |
        v
E6  Uji stabilitas K-Means (10 seed)
        |
        v
E7  Profiling cluster + pemilihan solusi final
        |
        +-------------------------------+
        |                               |
        v                               v
E8  Visualisasi final + summary   9.1 Alternatif bisnis
                                      (log1p + K-Means k=3)
```

Peta bagian notebook:

| Bagian | Jenis | Isi utama | Artefak utama |
|---|---|---|---|
| 1 | Setup | Import, konstanta, unduh data, validasi, helper | Tidak ada (kecuali data mentah) |
| 2 | E0 | EDA: statistik, skewness, korelasi, distribusi | 6 CSV, 4 PNG |
| 3 | E1 | Perbandingan `raw` vs `log1p` | 1 CSV, 1 JSON, 1 PNG |
| 4 | E2 | Tuning K-Means | 1 CSV, 1 JSON, 2 PNG |
| 5 | E3 | Tuning Agglomerative Ward | 1 CSV, 1 JSON, 2 PNG |
| 6 | E4 | Tuning DBSCAN | 1 CSV, 1 JSON, 2 PNG |
| 7 | E5 | Perbandingan head-to-head | 2 CSV, 1 PNG |
| 8 | E6 | Stabilitas K-Means | 2 CSV, 2 PNG |
| 9 | E7 | Profiling, penamaan, alternatif raw K-Means | 9 CSV/JSON, 2 PNG |
| 9.1 | E7.2 | Alternatif bisnis log1p + K-Means k=3 | 7 CSV, 1 PNG |
| 10 | E8 | PCA final, heatmap, `summary.json` | 1 JSON, 3 PNG |

Jumlah total artefak yang dihasilkan pada run terakhir:

- **35 file** di `reports/results/` (CSV dan JSON).
- **20 file PNG** di `reports/figures/`.

## 3. Setup dan Helper Functions

### 3.1 Import dan konstanta

Sel pertama mengimpor:

- `json`, `time`, `Path`
- `numpy`, `pandas`
- `matplotlib.pyplot`, `seaborn`
- `scipy.cluster.hierarchy`
- `KMeans`, `AgglomerativeClustering`, `DBSCAN` dari scikit-learn
- `PCA`
- Metrik: `silhouette_score`, `davies_bouldin_score`,
  `calinski_harabasz_score`, `adjusted_rand_score`,
  `normalized_mutual_info_score`
- `NearestNeighbors`, `StandardScaler`

Konstanta penting:

| Konstanta | Nilai | Fungsi |
|---|---|---|
| `FEATURES` | 6 nama fitur | Kolom yang dipakai clustering |
| `DATA_PATH` | `data/raw/wholesale_customers.csv` | Lokasi data mentah |
| `RESULTS_DIR` | `reports/results` | Lokasi tabel/JSON |
| `FIGURES_DIR` | `reports/figures` | Lokasi gambar |
| `RANDOM_STATE` | `42` | Seed K-Means dan PCA |

Direktori `data/raw`, `reports/results`, dan `reports/figures` dibuat otomatis
dengan `mkdir(parents=True, exist_ok=True)`. Notebook harus dijalankan dari
**root repositori** karena semua path bersifat relatif.

### 3.2 Unduh dan validasi data

Notebook memakai URL UCI:

```text
https://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.csv
```

Alurnya:

1. Jika `DATA_PATH` belum ada, notebook mengunduh CSV ke file `.tmp`.
2. File `.tmp` dipindahkan ke `DATA_PATH` dengan `Path.replace()` agar tidak
   meninggalkan file setengah jadi.
3. Jika unduhan gagal, file `.tmp` dihapus dan muncul `RuntimeError` dengan
   instruksi mengunduh manual.
4. Jika file sudah ada, notebook hanya mencetak konfirmasi.

`load_data()` membaca CSV dan mengganti nama kolom `Delicassen` menjadi
`Delicatessen`. `validate_data()` memeriksa:

- shape tepat `(440, 8)`;
- urutan kolom tepat `Channel`, `Region`, lalu 6 fitur;
- tidak ada missing value;
- semua kolom numerik;
- `Channel` hanya berisi 1 atau 2;
- `Region` hanya berisi 1, 2, atau 3.

Validasi ini membuat notebook **spesifik untuk dataset ini**, bukan pipeline
generik. Jika shape atau urutan kolom berubah, eksekusi akan berhenti dengan
`AssertionError`.

### 3.3 Helper functions

| Helper | Signature | Fungsi |
|---|---|---|
| `jsonable` | `jsonable(obj)` | Konversi tipe NumPy/pandas menjadi tipe JSON |
| `save_table` | `save_table(df, name)` | Simpan DataFrame ke `reports/results/` sebagai CSV |
| `save_fig` | `save_fig(fig, name)` | Simpan figure ke `reports/figures/` pada 300 dpi |
| `fit_scaler` | `fit_scaler(df, variant)` | `raw`/`log1p` + `StandardScaler` |
| `inverse_spend` | `inverse_spend(X_scaled, scaler, variant)` | Kembalikan ke satuan asli |
| `cluster_metrics` | `cluster_metrics(X, labels)` | Silhouette, Davies-Bouldin, Calinski-Harabasz |
| `external_metrics` | `external_metrics(labels, channel)` | ARI dan NMI terhadap `Channel` |
| `fit_kmeans` | `fit_kmeans(X, k, seed=42)` | K-Means dengan `n_init=20`, `max_iter=300` |
| `fit_agglomerative` | `fit_agglomerative(X, k)` | Agglomerative Ward, Euclidean |

#### `jsonable`

Mengubah secara rekursif:

- `dict`, `list`, `tuple`;
- `np.integer` menjadi `int`;
- `np.floating` menjadi `float`;
- `np.ndarray` menjadi `list`;
- `np.bool_` menjadi `bool`.

Tanpa helper ini, `json.dump` bisa gagal karena tipe NumPy tidak selalu
serializable.

#### `save_table` dan `save_fig`

- `save_table` selalu memakai `index=False`, sehingga index DataFrame tidak
  ikut tersimpan. Pengecualian: `stability_ari_matrix.csv` disimpan langsung
  dengan `to_csv` dan **mempertahankan index**.
- `save_fig` memakai `dpi=300`, `bbox_inches="tight"`, lalu `plt.close(fig)`.
  Karena figure ditutup, gambar tidak ditampilkan inline di notebook; gambar
  hanya tersimpan sebagai file. Ini mencegah duplikasi output dan menjaga
  ukuran notebook.

#### `fit_scaler`

```python
X = df[FEATURES].to_numpy(dtype=float)
if variant == "log1p":
    X = np.log1p(X)
elif variant != "raw":
    raise ValueError(...)
scaler = StandardScaler().fit(X)
return scaler.transform(X), scaler
```

Detail penting:

- `raw` berarti nilai asli, lalu di-standardisasi.
- `log1p` berarti `log(1 + x)`, lalu di-standardisasi.
- Scaler di-fit pada **seluruh 440 baris**. Ini acceptable untuk clustering
  unsupervised, tetapi bukan praktik yang tepat untuk pipeline prediktif
  dengan train/test split.
- Tidak ada data terproses yang disimpan ke disk; semua transformasi
  in-memory.

#### `inverse_spend`

Mengembalikan data ke satuan asli:

```python
X = scaler.inverse_transform(X_scaled)
if variant == "log1p":
    X = np.expm1(X)
```

Dipakai agar profil cluster bisa dibaca dalam satuan belanja asli, bukan
z-score. Notebook memverifikasi bahwa hasil invers sama dengan data asli
dengan toleransi `1e-6`.

#### `cluster_metrics`

Ini helper paling penting untuk memahami DBSCAN. Logikanya:

```python
mask = labels != -1
n_clusters = len(set(labels[mask]))
n_noise = (~mask).sum()
noise_ratio = n_noise / len(labels)
```

- Label `-1` adalah noise DBSCAN dan **tidak** dihitung sebagai cluster.
- `n_clusters` hanya menghitung label valid.
- Metrik internal dihitung pada `X[mask]` dan `labels[mask]`, yaitu hanya
  titik non-noise.
- Jika cluster kurang dari 2 atau jumlah titik non-noise tidak cukup,
  silhouette/DB/CH diisi `NaN`.

Konsekuensinya: metrik DBSCAN **tidak dihitung pada 440 titik**, melainkan
pada titik non-noise. Untuk konfigurasi terpilih, metrik dihitung pada
**374 titik** karena 66 titik menjadi noise.

#### `external_metrics`

Menggunakan filter noise yang sama:

- Jika cluster valid kurang dari 2 atau nilai `Channel` valid kurang dari 2,
  ARI/NMI diisi `NaN`.
- Jika valid, ARI dan NMI dihitung antara `Channel` dan label cluster pada
  titik non-noise.

ARI/NMI adalah **proxy**, bukan ground truth. `Channel` bukan label segmentasi
yang sebenarnya; ia hanya kolom pendukung yang berkorelasi dengan perilaku
belanja.

#### `fit_kmeans` dan `fit_agglomerative`

- K-Means: `n_clusters=k`, `n_init=20`, `max_iter=300`, `random_state=seed`.
- Agglomerative: `n_clusters=k`, `linkage="ward"`, `metric="euclidean"`.

Agglomerative dan DBSCAN bersifat deterministik diberikan parameter yang sama.
K-Means dapat menghasilkan solusi berbeda tergantung seed, sehingga diuji
stabilitasnya di E6.

> Catatan kompatibilitas: parameter `metric` pada `AgglomerativeClustering`
> mengikuti API scikit-learn versi yang dipakai proyek (1.9.x). Versi lama
> mungkin memakai nama parameter `affinity`.

### 3.4 Uji helper

Sel setelah helper menjalankan smoke test:

- `X_raw` dan `X_log` berbentuk `(440, 6)`;
- rata-rata `X_raw` mendekati 0;
- invers transform `log1p` mengembalikan data asli;
- `load_data` melempar `FileNotFoundError` untuk path yang tidak ada.

`X_raw` dan `X_log` hanya dipakai untuk assertion ini; E1 menghitung ulang
scaler per varian. Ini sedikit redundan, tetapi berfungsi sebagai pemeriksaan
awal bahwa helper bekerja.

## 4. E0 — Exploratory Data Analysis

E0 memeriksa kualitas data dan karakteristik distribusi sebelum clustering.
Sel ini menghasilkan 6 CSV dan 4 PNG.

### 4.1 Statistik deskriptif

`df[FEATURES].describe().T` menghasilkan count, mean, std, min, quartile,
dan max. Notebook menambahkan:

- `skewness` dari `df[FEATURES].skew()`;
- `missing` dari `df[FEATURES].isna().sum()`.

Hasil utama:

| Fitur | Mean | Std | Median | Max | Skewness |
|---|---:|---:|---:|---:|---:|
| Fresh | 12000.30 | 12647.33 | 8504.0 | 112151 | 2.561 |
| Milk | 5796.27 | 7380.38 | 3627.0 | 73498 | 4.054 |
| Grocery | 7951.28 | 9503.16 | 4755.5 | 92780 | 3.587 |
| Frozen | 3071.93 | 4854.67 | 1526.0 | 60869 | 5.908 |
| Detergents_Paper | 2881.49 | 4767.85 | 816.5 | 40827 | 3.632 |
| Delicatessen | 1524.87 | 2820.11 | 965.5 | 47943 | 11.152 |

Temuan:

- Semua fitur **right-skewed**; `Delicatessen` paling ekstrem (11.15),
  diikuti `Frozen` (5.91) dan `Milk` (4.05).
- Tidak ada missing value.
- Tidak ada baris duplikat (`dup_count = 0`).
- Rentang nilai sangat lebar (mis. `Fresh` 3 sampai 112151), sehingga
  standardisasi diperlukan agar K-Means dan Agglomerative tidak didominasi
  fitur berskala besar.

### 4.2 Distribusi Channel dan Region

| Kolom | Nilai | Jumlah |
|---|---|---:|
| Channel | 1 (Horeca) | 298 |
| Channel | 2 (Retail) | 142 |
| Region | 1 (Lisbon) | 77 |
| Region | 2 (Oporto) | 47 |
| Region | 3 (Other) | 316 |

Crosstab `Channel` × `Region`:

| Channel | Region 1 | Region 2 | Region 3 |
|---|---:|---:|---:|
| 1 | 59 | 28 | 211 |
| 2 | 18 | 19 | 105 |

Dataset didominasi `Channel 1` (Horeca, 67.7%) dan `Region 3` (Other, 71.8%).
Komposisi ini penting saat membaca crosstab cluster: cluster besar akan
otomatis didominasi Horeca dan Other, bukan karena algoritma “menemukan”
pola tersebut.

### 4.3 Korelasi

Korelasi Pearson antar fitur:

| Pasangan | Korelasi | Interpretasi |
|---|---:|---|
| Grocery–Detergents_Paper | 0.925 | Sangat kuat; kedua fitur membawa informasi mirip |
| Milk–Grocery | 0.728 | Kuat |
| Milk–Detergents_Paper | 0.662 | Cukup kuat |
| Fresh–Frozen | 0.346 | Sedang |
| Delicatessen–Milk | 0.406 | Sedang |
| Fresh–Grocery | -0.012 | Hampir tidak ada |
| Fresh–Detergents_Paper | -0.102 | Lemah negatif |

Implikasi:

- Ada **redundansi** antara `Grocery` dan `Detergents_Paper`. Ini tidak
  dihilangkan karena notebook ingin mempertahankan interpretasi bisnis per
  kategori; namun perlu diingat saat membaca jarak Euclidean.
- `Fresh` dan `Frozen` relatif independen dari kelompok `Milk/Grocery/
  Detergents`, yang membantu menjelaskan mengapa segmen Horeca fresh-heavy
  dan Retail grocery-heavy muncul pada alternatif `log1p`.

### 4.4 Artefak E0

| File | Isi |
|---|---|
| `eda_descriptive.csv` | Statistik deskriptif + skewness + missing |
| `eda_skewness.csv` | Subset skewness per fitur |
| `eda_channel_counts.csv` | Jumlah per Channel |
| `eda_region_counts.csv` | Jumlah per Region |
| `eda_channel_region.csv` | Crosstab Channel × Region |
| `eda_correlation.csv` | Matriks korelasi |
| `eda_histograms.png` | Histogram + KDE 6 fitur |
| `eda_boxplots.png` | Boxplot 6 fitur |
| `eda_correlation.png` | Heatmap korelasi |
| `eda_channel_region.png` | Countplot Channel dan Region |

`eda_skewness.csv` sebenarnya duplikat sebagian dari `eda_descriptive.csv`.
Ini redundansi kecil yang tidak memengaruhi analisis.

## 5. E1 — Perbandingan Preprocessing

E1 membandingkan dua varian preprocessing:

1. `raw`: nilai asli + `StandardScaler`.
2. `log1p`: `log(1 + x)` + `StandardScaler`.

Untuk setiap varian, notebook menjalankan K-Means dan Agglomerative pada
`k = 2..10`. Total konfigurasi:

```text
2 varian × 2 algoritma × 9 nilai k = 36 baris
```

Hasil lengkap disimpan di `preprocessing_comparison.csv`. Notebook hanya
menampilkan `head()` (5 baris pertama, yaitu `raw` + K-Means untuk `k=2..6`),
bukan seluruh 36 baris.

### 5.1 Aturan pemilihan varian

Notebook mengambil silhouette terbaik per kombinasi `(variant, algorithm)`,
lalu merata-ratakan dua nilai terbaik tersebut:

```python
best = preprocessing_results.groupby(["variant", "algorithm"])["silhouette"].max().unstack()
variant_scores = best.mean(axis=1)
selected_variant = variant_scores.idxmax()
if selisih skor teratas < 0.02:
    selected_variant = "log1p"
```

Hasil:

| Varian | K-Means terbaik | Agglomerative terbaik | Rata-rata |
|---|---:|---:|---:|
| `raw` | 0.613694 | 0.792457 | **0.703075** |
| `log1p` | 0.290328 | 0.258495 | 0.274412 |

`raw` menang jauh (selisih 0.428663), sehingga aturan tie-break `< 0.02`
tidak aktif. `SELECTED_VARIANT = "raw"`.

### 5.2 Mengapa memakai rata-rata dua algoritma?

Aturan ini memberi bobot sama pada K-Means dan Agglomerative, bukan hanya
mengambil satu nilai terbaik global. Tujuannya agar varian tidak dipilih
hanya karena satu algoritma kebetulan sangat cocok. Trade-off-nya: varian
yang baik untuk satu algoritma tetapi buruk untuk algoritma lain bisa
tereliminasi.

### 5.3 Artefak E1

| File | Isi |
|---|---|
| `preprocessing_comparison.csv` | 36 konfigurasi dengan metrik internal |
| `preprocessing_selection.json` | Varian terpilih, skor, dan aturan |
| `preprocessing_silhouette.png` | Silhouette vs `k` untuk kedua varian |

## 6. E2 — Tuning K-Means

E2 menjalankan K-Means pada `X_selected` (varian `raw`) untuk `k = 2..10`.
Setiap model diukur dengan `cluster_metrics`.

### 6.1 Hasil tuning

| k | Inertia | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---:|---:|---:|---:|---:|
| 2 | 1954.648 | **0.613694** | 1.133011 | 153.575 |
| 3 | 1608.431 | 0.548287 | 0.927935 | 140.135 |
| 4 | 1317.838 | 0.348471 | 1.147466 | 145.810 |
| 5 | 1058.771 | 0.369040 | 0.912493 | 162.413 |
| 6 | 915.741 | 0.378229 | 0.791782 | 163.437 |
| 7 | 822.722 | 0.303489 | 0.887687 | 159.406 |
| 8 | 737.386 | 0.320116 | 0.901358 | 159.236 |
| 9 | 661.450 | 0.309028 | 0.940715 | 161.153 |
| 10 | 605.915 | 0.311214 | 0.870176 | 160.392 |

Temuan:

- `k=2` memiliki silhouette tertinggi (0.613694).
- Inertia menurun monoton seiring `k`, seperti yang diharapkan; karena itu
  inertia tidak dipakai sebagai kriteria tunggal.
- Davies-Bouldin terendah ada di `k=6` (0.791782), bukan `k=2`.
- Calinski-Harabasz tertinggi ada di `k=6` (163.437), bukan `k=2`.

Perbedaan ini menunjukkan bahwa metrik internal tidak selalu sependapat.
Notebook memakai **silhouette** sebagai kriteria utama, sedangkan DB dan CH
menjadi diagnostik pembanding.

### 6.2 Ukuran cluster

K-Means `k=2` menghasilkan label dengan ukuran:

```text
[36, 404]
```

Artinya satu cluster berisi 36 pelanggan dan cluster lain 404 pelanggan.
Ini tidak seimbang, tetapi jauh lebih seimbang daripada Agglomerative
(434/6).

### 6.3 Artefak E2

| File | Isi |
|---|---|
| `kmeans_tuning.csv` | Metrik untuk `k=2..10` |
| `kmeans_selected.json` | `best_k=2`, metrik terbaik, dan tetangga `k=3` |
| `kmeans_elbow.png` | Inertia vs `k` |
| `kmeans_silhouette.png` | Silhouette vs `k` |

## 7. E3 — Tuning Agglomerative Ward

E3 menjalankan Agglomerative Ward pada `X_selected` untuk `k = 2..10`.

### 7.1 Hasil tuning

| k | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---:|---:|---:|---:|
| 2 | **0.792457** | 0.908645 | 105.442 |
| 3 | 0.264609 | 1.284521 | 111.151 |
| 4 | 0.267015 | 0.924472 | 120.131 |
| 5 | 0.239884 | 0.972721 | 128.645 |
| 6 | 0.234250 | 1.010046 | 132.226 |
| 7 | 0.244057 | 0.926256 | 141.086 |
| 8 | 0.252038 | 1.032146 | 143.887 |
| 9 | 0.272026 | 0.981747 | 145.772 |
| 10 | 0.279543 | 0.877665 | 148.209 |

Temuan:

- `k=2` sangat dominan (0.792457), lalu turun tajam ke 0.264609 pada `k=3`.
- Pola ini mengindikasikan adanya **pemisahan alami dua kelompok** pada data
  `raw`, tetapi kelompok yang terpisah sangat tidak seimbang.
- `k=10` memiliki Davies-Bouldin terendah (0.877665) dan CH tertinggi
  (148.209), tetapi silhouette-nya hanya 0.279543. Sekali lagi, metrik tidak
  sependapat.

### 7.2 Ukuran cluster dan dendrogram

Agglomerative `k=2` menghasilkan ukuran:

```text
[434, 6]
```

Enam pelanggan dipisahkan sebagai cluster tersendiri. Mereka adalah pelanggan
dengan belanja sangat besar di hampir semua kategori. Karena jaraknya sangat
jauh dari 434 pelanggan lain, silhouette menjadi tinggi.

Dendrogram (`agglomerative_dendrogram.png`) memperlihatkan penggabungan
bertahap; garis potong pada `k=2` memisahkan cabang kecil berisi 6 observasi.

### 7.3 Artefak E3

| File | Isi |
|---|---|
| `agglomerative_tuning.csv` | Metrik untuk `k=2..10` |
| `agglomerative_selected.json` | `best_k=2`, metrik terbaik, dan tetangga `k=3` |
| `agglomerative_dendrogram.png` | Dendrogram Ward |
| `agglomerative_silhouette.png` | Silhouette vs `k` |

## 8. E4 — Tuning DBSCAN

DBSCAN tidak memakai `k`. Ia memakai:

- `minPts` (di scikit-learn: `min_samples`);
- `eps` (radius tetangga).

### 8.1 Grid pencarian

Notebook mencoba:

```text
minPts ∈ {4, 5, 6, 8, 10}
eps    ∈ persentil 80, 85, 90, 95 dari k-distance
```

Untuk setiap `minPts`, notebook menghitung jarak ke tetangga ke-`minPts`
dengan `NearestNeighbors(n_neighbors=minPts)`, mengurutkannya, lalu mengambil
empat persentil. Karena `eps` bergantung pada distribusi k-distance masing-
masing `minPts`, grid ini **bukan** Cartesian product dari `eps` tetap.

Total konfigurasi:

```text
5 nilai minPts × 4 nilai eps = 20 baris
```

Notebook hanya menampilkan `head()` (5 baris pertama), bukan seluruh 20 baris.

### 8.2 Hasil

Dari 20 konfigurasi:

- **19 konfigurasi menghasilkan 1 cluster** (semua titik non-noise bergabung,
  atau hanya noise + satu cluster).
- **1 konfigurasi menghasilkan 2 cluster**, yaitu:
  - `minPts = 4`
  - `eps = 0.793561`
  - `n_clusters = 2`
  - `n_noise = 66` (15% dari 440)
  - silhouette = 0.104987
  - Davies-Bouldin = 1.108774
  - Calinski-Harabasz = 4.460979

Ukuran label DBSCAN terpilih:

```text
-1 : 66 titik (noise)
 0 : 370 titik
 1 : 4 titik
```

Cluster non-noise sangat tidak seimbang: 370 vs 4, ditambah 66 noise.

### 8.3 Aturan kelayakan

Notebook mendefinisikan DBSCAN “suitable” jika:

```python
(n_clusters >= 2) & (noise_ratio <= 0.30)
```

Jika ada kandidat suitable, dipilih silhouette tertinggi. Jika tidak ada,
notebook memilih konfigurasi dengan noise ratio terendah dan menandai
`dbscan_suitable = False`.

Ambang 30% adalah **keputusan desain**, bukan hasil optimasi. Tujuannya
menghindari solusi yang “membuang” terlalu banyak pelanggan sebagai noise.

### 8.4 Mengapa metrik DBSCAN tidak sepenuhnya sebanding

Metrik DBSCAN dihitung pada 374 titik non-noise, sedangkan K-Means dan
Agglomerative dihitung pada 440 titik. DBSCAN juga tidak menghukum noise
sebagai kesalahan cluster. Karena itu:

- perbandingan silhouette/DB/CH bersifat **indikatif**, bukan apple-to-apple;
- DBSCAN tidak bisa disimpulkan “kalah pada semua metrik” tanpa konteks;
- pada grid ini, DBSCAN memang tidak kompetitif, tetapi alasannya termasuk
  struktur data yang tidak padat dan grid `eps` yang terbatas.

### 8.5 Artefak E4

| File | Isi |
|---|---|
| `dbscan_tuning.csv` | 20 konfigurasi DBSCAN |
| `dbscan_selected.json` | Konfigurasi terpilih + status suitable |
| `dbscan_kdistance.png` | k-distance plot untuk 5 nilai `minPts` |
| `dbscan_eps_sweep.png` | Silhouette, jumlah cluster, noise ratio vs `eps` |

## 9. E5 — Head-to-head Comparison

E5 membandingkan konfigurasi terbaik dari ketiga algoritma pada `X_selected`
(varian `raw`).

### 9.1 Fungsi evaluasi

`evaluate_configuration()` menggabungkan:

- metrik internal dari `cluster_metrics`;
- metrik eksternal proxy dari `external_metrics`;
- runtime pengukuran dengan `time.perf_counter()`;
- nama algoritma dan string parameter.

Runtime diukur **satu kali** untuk setiap model pada run ini. Nilai runtime
bukan benchmark yang ketat: urutan eksekusi, cache CPU, dan overhead
first-call bisa memengaruhi hasil.

### 9.2 Tabel perbandingan

| Algoritma | Parameter | Runtime (s) | Cluster | Noise | Silhouette | Davies-Bouldin | Calinski-Harabasz | ARI | NMI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K-Means | `k=2` | 0.014014 | 2 | 0 | 0.613694 | 1.133011 | 153.575 | 0.167272 | 0.153675 |
| Agglomerative | `k=2` | 0.002888 | 2 | 0 | **0.792457** | **0.908645** | 105.442 | 0.022565 | 0.021986 |
| DBSCAN | `minPts=4, eps=0.7936` | 0.003854 | 2 | 66 | 0.104987 | 1.108774 | 4.461 | -0.012031 | 0.011276 |

Catatan:

- Agglomerative menang silhouette dan Davies-Bouldin.
- K-Means menang Calinski-Harabasz dan ARI/NMI proxy.
- DBSCAN memiliki Davies-Bouldin (1.108774) sedikit lebih baik daripada
  K-Means (1.133011), tetapi dihitung pada 374 titik non-noise. Klaim
  “DBSCAN kalah di semua metrik” tidak akurat.
- ARI Agglomerative sangat rendah (0.022565), artinya solusi 434/6 hampir
  tidak selaras dengan `Channel`. Ini bukan masalah jika tujuannya memang
  memisahkan outlier, tetapi penting untuk interpretasi bisnis.

### 9.3 Matched-k comparison

Karena K-Means dan Agglomerative sama-sama memilih `k=2`, notebook juga
membuat perbandingan matched-k. Loop `sorted({2, 2})` hanya berisi satu nilai,
sehingga file hanya memiliki 2 baris:

| Algoritma | Runtime (s) | Silhouette | Davies-Bouldin | Calinski-Harabasz | ARI | NMI |
|---|---:|---:|---:|---:|---:|---:|
| K-Means (matched-k) | 0.077616 | 0.613694 | 1.133011 | 153.575 | 0.167272 | 0.153675 |
| Agglomerative (matched-k) | 0.002721 | 0.792457 | 0.908645 | 105.442 | 0.022565 | 0.021986 |

Runtime K-Means matched-k (0.077616) jauh lebih tinggi daripada K-Means di
tabel utama (0.014014). Ini contoh mengapa runtime satu kali jalan tidak
boleh dijadikan dasar benchmark. Kemungkinan penyebabnya adalah overhead
first-call, cache, atau penjadwalan CPU, bukan perbedaan algoritma.

### 9.4 Duplicate sensitivity

Notebook memeriksa `df.duplicated().sum()`. Hasilnya 0, sehingga:

- `duplicate_sensitivity = None`;
- `duplicate_sensitivity.csv` **tidak dibuat**;
- assertion di E5 melewati pengecekan file tersebut.

Jika ada duplikat, notebook akan menghapus duplikat, fit ulang scaler,
menjalankan K-Means, dan menyimpan metrik pada data deduplikasi.

### 9.5 Artefak E5

| File | Isi |
|---|---|
| `comparison.csv` | Perbandingan tiga algoritma |
| `comparison_matched_k.csv` | Perbandingan K-Means vs Agglomerative pada `k` yang sama |
| `comparison_metrics.png` | Bar chart silhouette, DB, CH |

## 10. E6 — Uji Stabilitas K-Means

E6 menguji seberapa stabil K-Means `k=2` terhadap perubahan seed. Seed yang
dipakai: `42, 43, ..., 51` (10 seed). `k` **dipatok pada 2**; yang diuji
adalah konvergensi label, bukan pemilihan `k`.

### 10.1 Metrik stabilitas

| Metrik | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| Silhouette | 0.583077 | 0.018605 | 0.562633 | 0.613694 |
| Davies-Bouldin | 1.128553 | 0.047340 | 1.072498 | 1.182397 |
| Calinski-Harabasz | 153.695517 | 0.088753 | 153.557352 | 153.762209 |

Semua seed menghasilkan 2 cluster. Nilai silhouette seed 42 (0.613694) berada
di batas atas distribusi; rata-rata 10 seed lebih rendah (0.583077). Karena
itu, angka silhouette K-Means di tabel perbandingan perlu dibaca sebagai
**nilai seed 42**, bukan nilai tipikal.

### 10.2 ARI antar seed

Notebook membuat matriks ARI 10×10 dan menyimpannya sebagai
`stability_ari_matrix.csv` (dengan index, berbeda dari `save_table` biasa).

Ringkasan ARI off-diagonal:

- minimum: 0.801272
- maksimum: 1.0
- rata-rata: 0.898555

Beberapa pasangan seed menghasilkan partisi identik (ARI = 1.0), misalnya:

- seed 42 dan 50;
- seed 43, 46, dan 51;
- seed 44 dan 45.

Pola ini menunjukkan K-Means cenderung konvergen ke beberapa local optimum,
bukan sepenuhnya acak. Stabilitasnya cukup tinggi (ARI rata-rata ~0.90),
tetapi tidak sempurna: ada pasangan dengan ARI ~0.80.

### 10.3 Keterbatasan uji stabilitas

- Hanya K-Means yang diuji. Agglomerative dan DBSCAN deterministik diberikan
  parameter yang sama, sehingga tidak memerlukan uji seed.
- `k` tidak diuji ulang; stabilitas label pada `k=2` tidak membuktikan bahwa
  `k=2` adalah jumlah cluster terbaik.
- Tidak ada uji bootstrap atau confidence interval; variasi hanya dari seed
  inisialisasi K-Means.

### 10.4 Artefak E6

| File | Isi |
|---|---|
| `stability_metrics.csv` | Metrik untuk 10 seed |
| `stability_ari_matrix.csv` | Matriks ARI 10×10 |
| `stability_metrics.png` | Boxplot metrik antar seed |
| `stability_ari.png` | Heatmap ARI antar seed |

## 11. E7 — Profiling Cluster dan Insight Bisnis

E7 memilih solusi final, mengembalikan data ke satuan asli, lalu membuat
profil cluster dan nama segmen.

### 11.1 Pemilihan solusi final

Kandidat:

- K-Means `k=2` (silhouette 0.613694);
- Agglomerative `k=2` (silhouette 0.792457);
- DBSCAN terpilih (silhouette 0.104987), jika suitable.

Aturan: pilih silhouette tertinggi di antara kandidat dengan minimal 2
cluster dan silhouette finite. Hasilnya:

```json
{
  "algorithm": "Agglomerative",
  "n_clusters": 2,
  "metrics": {
    "silhouette": 0.792457,
    "davies_bouldin": 0.908645,
    "calinski_harabasz": 105.442
  }
}
```

Hasil ini disimpan di `final_solution.json`.

### 11.2 Inverse transform

`X_original = inverse_spend(X_selected, scaler_selected, SELECTED_VARIANT)`
mengembalikan data ke satuan belanja asli. Notebook memverifikasi bahwa
`X_original` sama dengan `df[FEATURES]` dengan toleransi `1e-6`.

Profil cluster dan crosstab dibuat dari `X_original`, sehingga angka mean/
median dapat dibaca dalam satuan uang, bukan z-score.

### 11.3 Profil cluster final

| Cluster | Fresh | Milk | Grocery | Frozen | Detergents_Paper | Delicatessen | n |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11786.33 | 5274.43 | 7306.52 | 2999.85 | 2575.45 | 1404.28 | 434 |
| 1 | 27477.00 | 43542.17 | 54588.50 | 8285.67 | 25018.33 | 10247.83 | 6 |

Cluster 0 adalah pelanggan “normal” dengan belanja moderat. Cluster 1 adalah
6 pelanggan dengan belanja sangat besar di semua kategori.

### 11.4 Crosstab Channel dan Region

Cluster × Channel:

| Cluster | Channel 1 (Horeca) | Channel 2 (Retail) |
|---:|---:|---:|
| 0 | 297 | 137 |
| 1 | 1 | 5 |

Cluster × Region:

| Cluster | Region 1 | Region 2 | Region 3 |
|---:|---:|---:|---:|
| 0 | 77 | 46 | 311 |
| 1 | 0 | 1 | 5 |

Cluster 1 berisi 5 dari 6 pelanggan Retail. Namun karena hanya 6 pelanggan,
proporsi ini tidak stabil secara statistik dan tidak boleh digeneralisasi.

### 11.5 Penamaan segmen

Aturan penamaan untuk solusi final:

1. Jika rata-rata total belanja cluster ≥ 2× median total belanja
   keseluruhan, beri nama **“Pelanggan bernilai sangat tinggi (outlier)”**.
2. Jika tidak, hitung rasio rata-rata fitur cluster terhadap rata-rata
   keseluruhan, ambil dua rasio terbesar, lalu beri nama
   **“Pelanggan reguler — dominan X & Y”**.

Hasil:

| Cluster | Nama | Alasan |
|---:|---|---|
| 0 | Pelanggan reguler — dominan Fresh & Frozen | Rasio Fresh 0.98x, Frozen 0.98x |
| 1 | Pelanggan bernilai sangat tinggi (outlier) | Rata-rata total belanja 169,160; >2× median 27,492; hanya 6 pelanggan |

Nuansa penting: label cluster 0 “dominan Fresh & Frozen” berarti **dua fitur
dengan rasio tertinggi**, bukan bahwa kedua fitur tersebut di atas rata-rata.
Rasio 0.98x justru sedikit **di bawah** rata-rata. Jadi “dominan” di sini
bersifat relatif terhadap fitur lain, bukan absolut.

### 11.6 Alternatif K-Means raw `k=3` dan `k=4`

Sebagai pembanding, notebook juga menjalankan K-Means pada data `raw` untuk
`k=3` dan `k=4`:

| k | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---:|---:|---:|---:|
| 3 | 0.548287 | 0.927935 | 140.135 |
| 4 | 0.348471 | 1.147466 | 145.810 |

Hasil ini disimpan sebagai `raw_kmeans_alternative_comparison.csv` dan
profilnya sebagai `raw_kmeans_alternative_k3_profile.csv` dan
`raw_kmeans_alternative_k4_profile.csv`.

**Penting:** `raw_kmeans_alternative_*` adalah K-Means pada varian `raw`,
bukan alternatif `log1p`. Alternatif bisnis yang dibahas di §9.1 adalah
`robust_log1p_kmeans_*`. Nama lama `alternative_kmeans_*` sudah diganti agar
tidak menimbulkan kebingungan.

### 11.7 Artefak E7

| File | Isi |
|---|---|
| `final_solution.json` | Algoritma final, jumlah cluster, metrik |
| `cluster_profile_mean.csv` | Rata-rata fitur per cluster (satuan asli) |
| `cluster_profile_median.csv` | Median fitur per cluster |
| `cluster_channel_crosstab.csv` | Crosstab cluster × Channel |
| `cluster_region_crosstab.csv` | Crosstab cluster × Region |
| `cluster_names.csv` | Nama dan rationale segmen |
| `raw_kmeans_alternative_comparison.csv` | Metrik K-Means raw `k=3/4` |
| `raw_kmeans_alternative_k3_profile.csv` | Profil K-Means raw `k=3` |
| `raw_kmeans_alternative_k4_profile.csv` | Profil K-Means raw `k=4` |
| `cluster_profile_heatmap.png` | Heatmap profil rata-rata |
| `cluster_boxplots.png` | Boxplot fitur per cluster |

### 11.8 Keterbatasan profiling

- Cluster 1 hanya 6 pelanggan; mean-nya sangat sensitif terhadap nilai
  ekstrem. Median tersedia di `cluster_profile_median.csv` untuk pembacaan
  yang lebih robust.
- Penamaan segmen adalah **heuristik aturan**, bukan validasi bisnis.
- Notebook tidak menyimpan label cluster per pelanggan. Yang disimpan hanya
  profil agregat, crosstab, dan nama. Jika segmentasi per pelanggan
  dibutuhkan, perlu menambahkan penyimpanan `profile_df` (mis.
  `cluster_assignments.csv`).

## 12. §9.1 — Alternatif Bisnis: `log1p` + K-Means `k=3`

### 12.1 Motivasi

Solusi final berbasis silhouette memilih Agglomerative `k=2` pada data `raw`.
Solusi itu memisahkan 6 pelanggan ekstrem, sehingga silhouette tinggi
(0.792457) tetapi segmennya tidak seimbang (434 vs 6). Untuk kebutuhan
bisnis, segmen dengan 6 pelanggan sulit dijadikan dasar strategi umum.

Karena itu notebook menambahkan analisis sensitivitas:

- preprocessing `log1p` + `StandardScaler`;
- K-Means dengan `k=3`;
- profil, crosstab, spend share, dan nama segmen.

Analisis ini bersifat **alternatif bisnis**, bukan pengganti aturan pemilihan
utama.

### 12.2 Metrik

| Metrik | Nilai |
|---|---:|
| Silhouette | 0.258278 |
| Davies-Bouldin | 1.348236 |
| Calinski-Harabasz | 152.837245 |
| ARI vs Channel | 0.345640 |
| NMI vs Channel | 0.296809 |

Perbandingan penting:

- Silhouette 0.258278 **tidak sebanding langsung** dengan silhouette 0.792457
  milik Agglomerative, karena dihitung pada ruang fitur yang berbeda
  (`log1p` + scaler vs `raw` + scaler).
- ARI 0.345640 jauh lebih tinggi daripada Agglomerative final (0.022565),
  artinya segmen `log1p k=3` lebih selaras dengan `Channel`. Tetapi `Channel`
  bukan ground truth, jadi ini bukan bukti kebenaran segmentasi.
- `k=3` adalah pilihan bisnis untuk mendapatkan tiga segmen yang actionable,
  bukan pilihan yang memaksimalkan silhouette. Analisis sensitivitas di
  laporan menunjukkan `k=2` pada `log1p` memiliki silhouette dan ARI lebih
  tinggi, tetapi hanya menghasilkan dua segmen.

### 12.3 Profil cluster

| Cluster | Fresh | Milk | Grocery | Frozen | Detergents_Paper | Delicatessen | n |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 17182.39 | 10658.08 | 13380.98 | 4181.11 | 5003.64 | 2867.22 | 145 |
| 1 | 11992.59 | 1995.43 | 2496.92 | 3277.84 | 425.91 | 892.50 | 212 |
| 2 | 2966.93 | 7010.90 | 12397.28 | 608.28 | 5446.23 | 795.00 | 83 |

Interpretasi:

- **Cluster 0** — belanja tinggi di semua kategori; segmen grosir volume
  tinggi.
- **Cluster 1** — Fresh dan Frozen moderat, tetapi Milk/Grocery/Detergents
  sangat rendah; khas Horeca yang lebih fokus bahan segar.
- **Cluster 2** — Grocery dan Detergents tinggi, Fresh/Frozen rendah; khas
  Retail yang menjual kebutuhan rumah tangga.

### 12.4 Crosstab Channel

| Cluster | Channel 1 (Horeca) | Channel 2 (Retail) |
|---:|---:|---:|
| 0 | 56 | 89 |
| 1 | 209 | 3 |
| 2 | 33 | 50 |

Cluster 1 sangat didominasi Horeca (209 dari 212, ~99%). Cluster 2 memiliki
60% Retail. Cluster 0 campuran, sedikit lebih banyak Retail.

### 12.5 Spend share

| Cluster | n | Total spend | Share | Mean total spend |
|---:|---:|---:|---:|---:|
| 0 | 145 | 7,724,645 | 52.84% | 53,273.41 |
| 1 | 212 | 4,469,212 | 30.57% | 21,081.19 |
| 2 | 83 | 2,425,643 | 16.59% | 29,224.61 |

Cluster 0 adalah 33% pelanggan tetapi menyumbang ~53% total belanja. Ini
insight bisnis yang lebih actionable daripada cluster outlier 6 pelanggan.

### 12.6 Nama segmen

Aturan penamaan:

1. Jika semua rasio fitur > 1.2× rata-rata keseluruhan → **“Pelanggan grosir
   volume tinggi”**.
2. Jika share Horeca ≥ 70% → **“Horeca — fresh-heavy”**.
3. Jika share Retail ≥ 50% → **“Retail — grocery & detergen heavy”**.
4. Jika tidak → **“Segmen campuran”**.

Hasil:

| Cluster | Nama | Alasan |
|---:|---|---|
| 0 | Pelanggan grosir volume tinggi | Semua kategori >1.2× rata-rata |
| 1 | Horeca — fresh-heavy | 99% Channel 1; Milk/Grocery/Detergents rendah |
| 2 | Retail — grocery & detergen heavy | 60% Channel 2; Grocery/Detergents tinggi, Fresh rendah |

### 12.7 PCA alternatif

PCA 2D pada `X_log_selected` menghasilkan explained variance:

```text
PC1 = 44.08%
PC2 = 27.19%
Total = 71.27%
```

Scatter plot `pca_log1p_kmeans_k3.png` memberi gambaran visual pemisahan
tiga segmen. PCA hanya untuk visualisasi; clustering tetap dilakukan pada
6 dimensi terstandardisasi, bukan pada 2 komponen PCA.

### 12.8 Artefak §9.1

| File | Isi |
|---|---|
| `robust_log1p_kmeans_selection.csv` | Metrik K-Means log1p `k=3` + ARI/NMI |
| `robust_log1p_kmeans_profile_mean.csv` | Rata-rata fitur per cluster |
| `robust_log1p_kmeans_profile_median.csv` | Median fitur per cluster |
| `robust_log1p_kmeans_channel_crosstab.csv` | Crosstab cluster × Channel |
| `robust_log1p_kmeans_region_crosstab.csv` | Crosstab cluster × Region |
| `robust_log1p_kmeans_spend_share.csv` | Total dan share belanja per cluster |
| `robust_log1p_kmeans_names.csv` | Nama dan rationale segmen |
| `pca_log1p_kmeans_k3.png` | PCA 2D untuk alternatif bisnis |

### 12.9 Keterbatasan alternatif

- Metrik internal tidak sebanding langsung dengan solusi `raw`.
- `k=3` dipilih untuk kebutuhan segmen, bukan karena metrik optimal.
- Nama segmen tetap heuristik; validasi dengan data bisnis nyata belum
  dilakukan.
- Analisis ini tidak mengubah `final_solution.json`; solusi final tetap
  Agglomerative `k=2`.

## 13. E8 — Visualisasi Final dan Ringkasan Artefak

### 13.1 PCA final

PCA 2D pada `X_selected` (raw + scaler) menghasilkan:

```text
PC1 = 44.08%
PC2 = 28.38%
Total = 72.46%
```

Scatter plot `pca_clusters.png` menampilkan cluster final. Kode juga
menangani label noise `-1` jika algoritma final adalah DBSCAN; pada run ini
final adalah Agglomerative, sehingga tidak ada noise.

PCA hanya untuk visualisasi. Jarak dan metrik clustering tetap dihitung pada
6 fitur terstandardisasi.

### 13.2 Heatmap crosstab

Dua heatmap disimpan:

- `cluster_channel_heatmap.png` — cluster vs Channel;
- `cluster_region_heatmap.png` — cluster vs Region.

Keduanya memakai crosstab yang sudah dibuat di E7.

### 13.3 `summary.json`

`summary.json` adalah ringkasan mesin-terbaca dari seluruh eksperimen. Keys:

| Key | Tipe | Isi |
|---|---|---|
| `dataset_shape` | list | `[440, 8]` |
| `selected_variant` | string | `raw` |
| `kmeans_best_k` | int | `2` |
| `agglomerative_best_k` | int | `2` |
| `dbscan_suitable` | bool | `true` |
| `final_algorithm` | string | `Agglomerative` |
| `final_n_clusters` | int | `2` |
| `final_metrics` | object | Metrik internal solusi final |
| `cluster_names` | object | Nama segmen final, key string |
| `raw_kmeans_alternative` | list | Metrik K-Means raw `k=3/4` |
| `robust_log1p_kmeans` | object | Alternatif log1p `k=3` |
| `duplicate_sensitivity` | null | Tidak ada duplikat |

`robust_log1p_kmeans` berisi:

- `algorithm`: `"K-Means"`;
- `variant`: `"log1p"`;
- `k`: `3`;
- `metrics`: silhouette, DB, CH;
- `external_metrics`: ARI, NMI;
- `cluster_names`: nama tiga segmen;
- `spend_share`: total dan share belanja per cluster.

Catatan penting:

- `raw_kmeans_alternative` adalah **K-Means pada varian `raw`**, bukan
  alternatif `log1p`.
- `robust_log1p_kmeans` adalah alternatif bisnis `log1p`.
- `summary.json` tidak menyimpan label cluster per pelanggan, scaler, atau
  model terlatih.

### 13.4 Assertion E8

Sel terakhir memeriksa:

- `pca_clusters.png` ada;
- `summary.json` ada;
- `summary["final_n_clusters"] >= 2`.

Ini smoke test, bukan validasi lengkap semua artefak.

### 13.5 Artefak E8

| File | Isi |
|---|---|
| `summary.json` | Ringkasan seluruh eksperimen |
| `pca_clusters.png` | PCA 2D solusi final |
| `cluster_channel_heatmap.png` | Heatmap cluster vs Channel |
| `cluster_region_heatmap.png` | Heatmap cluster vs Region |

## 14. Indeks Artefak

### 14.1 `reports/results/` — 35 file

| Kelompok | File |
|---|---|
| E0 EDA | `eda_descriptive.csv`, `eda_skewness.csv`, `eda_channel_counts.csv`, `eda_region_counts.csv`, `eda_channel_region.csv`, `eda_correlation.csv` |
| E1 Preprocessing | `preprocessing_comparison.csv`, `preprocessing_selection.json` |
| E2 K-Means | `kmeans_tuning.csv`, `kmeans_selected.json` |
| E3 Agglomerative | `agglomerative_tuning.csv`, `agglomerative_selected.json` |
| E4 DBSCAN | `dbscan_tuning.csv`, `dbscan_selected.json` |
| E5 Perbandingan | `comparison.csv`, `comparison_matched_k.csv` |
| E6 Stabilitas | `stability_metrics.csv`, `stability_ari_matrix.csv` |
| E7 Profiling | `cluster_profile_mean.csv`, `cluster_profile_median.csv`, `cluster_channel_crosstab.csv`, `cluster_region_crosstab.csv`, `cluster_names.csv`, `final_solution.json` |
| E7 Alternatif raw | `raw_kmeans_alternative_comparison.csv`, `raw_kmeans_alternative_k3_profile.csv`, `raw_kmeans_alternative_k4_profile.csv` |
| §9.1 Alternatif log1p | `robust_log1p_kmeans_selection.csv`, `robust_log1p_kmeans_profile_mean.csv`, `robust_log1p_kmeans_profile_median.csv`, `robust_log1p_kmeans_channel_crosstab.csv`, `robust_log1p_kmeans_region_crosstab.csv`, `robust_log1p_kmeans_spend_share.csv`, `robust_log1p_kmeans_names.csv` |
| E8 Ringkasan | `summary.json` |

`duplicate_sensitivity.csv` tidak ada karena dataset tidak memiliki duplikat.
Jika duplikat ditemukan, file itu akan dibuat oleh E5.

### 14.2 `reports/figures/` — 20 PNG

| Kelompok | File |
|---|---|
| E0 EDA | `eda_histograms.png`, `eda_boxplots.png`, `eda_correlation.png`, `eda_channel_region.png` |
| E1 Preprocessing | `preprocessing_silhouette.png` |
| E2 K-Means | `kmeans_elbow.png`, `kmeans_silhouette.png` |
| E3 Agglomerative | `agglomerative_dendrogram.png`, `agglomerative_silhouette.png` |
| E4 DBSCAN | `dbscan_kdistance.png`, `dbscan_eps_sweep.png` |
| E5 Perbandingan | `comparison_metrics.png` |
| E6 Stabilitas | `stability_metrics.png`, `stability_ari.png` |
| E7 Profiling | `cluster_profile_heatmap.png`, `cluster_boxplots.png` |
| §9.1 Alternatif log1p | `pca_log1p_kmeans_k3.png` |
| E8 Final | `pca_clusters.png`, `cluster_channel_heatmap.png`, `cluster_region_heatmap.png` |

### 14.3 Artefak yang tidak dihasilkan

Notebook **tidak** menyimpan:

- data terproses (`data/processed/`) — preprocessing in-memory;
- scaler (`joblib`/`pickle`) — tidak diperlukan untuk analisis ini;
- model terlatih — notebook selalu fit ulang dari data mentah;
- label cluster per pelanggan — hanya profil agregat dan crosstab;
- laporan PDF — ekspor PDF bukan bagian dari notebook saat ini.

Jika proyek berkembang menjadi pipeline produksi, empat artefak pertama
biasanya perlu ditambahkan.

## 15. Keputusan Desain dan Trade-off

| Keputusan | Alasan | Trade-off |
|---|---|---|
| Standardisasi sebelum clustering | Fitur punya skala sangat berbeda | Interpretasi jarak menjadi relatif, bukan satuan asli |
| `raw` dipilih untuk eksperimen utama | Mean best silhouette jauh lebih tinggi | Solusi didominasi outlier |
| `log1p` dipakai untuk alternatif bisnis | Meredam skewness dan outlier | Metrik tidak sebanding langsung dengan `raw` |
| Silhouette sebagai kriteria utama | Tidak butuh ground truth; mengukur pemisahan | Cenderung menyukai cluster kecil yang terpisah jauh |
| DB dan CH sebagai diagnostik | Memberi sudut pandang lain | Tidak selalu sependapat dengan silhouette |
| ARI/NMI hanya proxy | `Channel` bukan ground truth | Tidak bisa dianggap akurasi |
| DBSCAN dievaluasi tanpa noise | Metrik cluster tidak masuk akal jika noise dihitung | Tidak apple-to-apple dengan K-Means/Agg |
| `k` dipatok pada 2 untuk stabilitas | Menguji konvergensi label, bukan pemilihan `k` | Tidak menjawab apakah `k=2` optimal |
| Runtime satu kali | Cukup untuk gambaran kasar | Tidak stabil; jangan dijadikan benchmark |
| Preprocessing in-memory | Dataset kecil, notebook jadi sumber kebenaran | Tidak ada cache untuk eksperimen lain |
| Nama segmen berbasis aturan | Cepat, transparan, dapat direproduksi | Tidak divalidasi dengan data bisnis |

## 16. Keterbatasan Analisis

1. **Tidak ada ground truth.** `Channel` hanya proxy; ARI/NMI tidak mengukur
   kebenaran segmentasi.
2. **Silhouette bias terhadap cluster terpisah jauh.** Agglomerative `k=2`
   menang karena 6 outlier, bukan karena segmentasi seimbang.
3. **Cluster outlier terlalu kecil.** Enam pelanggan tidak cukup untuk
   generalisasi; mean-nya sensitif terhadap nilai ekstrem.
4. **Perbandingan DBSCAN tidak sepenuhnya setara.** Metrik dihitung pada
   374 titik non-noise, bukan 440.
5. **Grid DBSCAN terbatas.** Hanya 5 nilai `minPts` dan 4 persentil `eps`;
   konfigurasi lain mungkin memberi hasil berbeda.
6. **Runtime bukan benchmark.** Diukur sekali, tanpa pengulangan, dan
   dipengaruhi overhead.
7. **Tidak ada uji statistik.** Tidak ada bootstrap, confidence interval,
   atau uji signifikansi perbedaan metrik.
8. **Tidak ada train/test split.** Wajar untuk clustering unsupervised,
   tetapi scaler di-fit pada seluruh data.
9. **Nama segmen heuristik.** Aturan penamaan tidak divalidasi dengan pakar
   bisnis atau data penjualan aktual.
10. **Alternatif `log1p k=3` bukan pilihan metrik-optimal.** Ia dipilih untuk
    kebutuhan tiga segmen yang actionable.
11. **PCA hanya visualisasi.** Dua komponen menangkap ~71–72% variance,
    tetapi clustering tetap di 6 dimensi.
12. **Tidak ada label per pelanggan.** Notebook tidak menyimpan assignment
    cluster per baris, sehingga segmentasi tidak langsung dapat dipakai untuk
    operasi CRM.

## 17. Cara Menjalankan Notebook

### 17.1 Prasyarat

- Python 3.14 (environment run terakhir: Python 3.14.10).
- Dependensi dari `requirements.txt` (versi sudah dipin).
- JupyterLab/Notebook atau VS Code dengan ekstensi Jupyter.
- Koneksi internet untuk unduhan pertama, atau CSV manual di
  `data/raw/wholesale_customers.csv`.

### 17.2 Langkah

```bash
cd /path/ke/repositori
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Lalu:

1. Buka `main.ipynb`.
2. Pilih kernel dari `.venv`.
3. Jalankan **Run All** dari sel paling atas.
4. Tunggu hingga sel terakhir `E8 OK`.

Notebook harus dijalankan dari **root repositori** karena path `data/`,
`reports/results/`, dan `reports/figures/` bersifat relatif.

### 17.3 Output

Setelah Run All:

- `reports/results/` berisi 35 CSV/JSON;
- `reports/figures/` berisi 20 PNG;
- `data/raw/wholesale_customers.csv` tetap menjadi satu-satunya data di
  folder `data/`.

Pada run terakhir, seluruh notebook selesai dalam sekitar 11 detik
berdasarkan timestamp eksekusi. Waktu ini sangat bergantung pada mesin dan
tidak boleh dijadikan patokan performa.

### 17.4 Ekspor PDF

Notebook saat ini **tidak** memiliki sel ekspor PDF. Jika PDF tetap
dibutuhkan, ekspor dilakukan di luar notebook dengan Pandoc/Typst atau alat
lain. Ini keputusan desain agar notebook fokus pada analisis dan tidak gagal
hanya karena binary eksternal tidak tersedia.

## 18. Checklist Assertion

Assertion di notebook berfungsi sebagai smoke test. Jika salah satu gagal,
eksekusi berhenti dan output berikutnya tidak dibuat.

| Bagian | Assertion utama | Yang dijamin |
|---|---|---|
| Helper | `X_raw.shape == (440, 6)`, `X_log.shape == (440, 6)` | Shape hasil scaler |
| Helper | `np.allclose(X_raw.mean(axis=0), 0)` | Standardisasi berhasil |
| Helper | `np.allclose(back, df[FEATURES])` | Inverse transform benar |
| Helper | `load_data(path_tidak_ada)` melempar `FileNotFoundError` | Validasi path |
| E0 | `df.shape == (440, 8)` | Shape data |
| E0 | `len(df[FEATURES].skew()) == 6` | Semua fitur terbaca |
| E0 | `eda_descriptive.csv`, `eda_histograms.png` ada | Artefak E0 |
| E1 | `SELECTED_VARIANT in {"raw", "log1p"}` | Varian valid |
| E1 | `X_selected.shape == (440, 6)` | Data terpilih siap |
| E1 | `len(preprocessing_results) == 36` | Grid 2×2×9 lengkap |
| E1 | `np.isfinite(silhouette).all()` | Tidak ada NaN di E1 |
| E2 | `len(kmeans_results) == 9` | Grid `k=2..10` |
| E2 | `2 <= KMEANS_BEST_K <= 10` | `k` valid |
| E2 | `len(set(kmeans_labels)) == KMEANS_BEST_K` | Jumlah cluster sesuai |
| E3 | `len(agglomerative_results) == 9` | Grid `k=2..10` |
| E3 | `len(set(agglomerative_labels)) == AGGLOMERATIVE_BEST_K` | Jumlah cluster sesuai |
| E4 | `len(dbscan_results) > 0` | Grid DBSCAN terisi |
| E4 | `noise_ratio` antara 0 dan 1 | Noise ratio valid |
| E4 | Jika suitable: 440 label dan ≥2 cluster | Label DBSCAN lengkap |
| E5 | `comparison` memuat K-Means dan Agglomerative | Perbandingan utama ada |
| E5 | `silhouette.notna().all()` | Metrik terpilih valid |
| E5 | ARI ∈ [-1, 1], NMI ∈ [0, 1] | Rentang metrik eksternal |
| E5 | `len(matched_k) >= 2` | Matched-k terisi |
| E6 | `len(stability) == 10` | 10 seed |
| E6 | `ari_matrix.shape == (10, 10)` | Matriks ARI lengkap |
| E6 | `np.allclose(np.diag(ari_matrix), 1.0)` | Diagonal ARI = 1 |
| E6 | `silhouette` finite | Metrik stabilitas valid |
| E7 | `profile_mean.shape[0] == jumlah cluster final` | Profil sesuai cluster |
| E7 | `profile_mean[FEATURES] >= 0` | Belanja non-negatif |
| E7 | `set(cluster_names) == set(final_labels)` | Semua cluster punya nama |
| E7 | `cluster_names.csv` ada | Artefak nama ada |
| E7 | `len(alt_comparison) == 2` | Alternatif raw `k=3/4` |
| E7.2 | `len(robust_mean) == ROBUST_K` | Profil alternatif lengkap |
| E7.2 | `robust_channel.sum() == 440` | Crosstab lengkap |
| E7.2 | `set(robust_names) == set(range(ROBUST_K))` | Semua cluster dinamai |
| E7.2 | `robust_spend["share"].sum() == 1` | Share belanja valid |
| E8 | `pca_clusters.png` ada | Visualisasi final ada |
| E8 | `summary.json` ada | Ringkasan ada |
| E8 | `summary["final_n_clusters"] >= 2` | Solusi final valid |

Assertion ini **tidak** memeriksa kualitas statistik solusi, hanya konsistensi
shape, rentang, dan keberadaan artefak.

## 19. Glosarium

| Istilah | Arti |
|---|---|
| **Clustering** | Pengelompokan objek tanpa label ground truth |
| **K-Means** | Algoritma partisi berbasis centroid; meminimalkan inertia |
| **Inertia** | Jumlah kuadrat jarak titik ke centroid cluster-nya |
| **Agglomerative Ward** | Penggabungan hierarkis yang meminimalkan kenaikan within-cluster variance |
| **DBSCAN** | Clustering berbasis kepadatan; dapat menemukan noise |
| **eps** | Radius maksimum tetangga DBSCAN |
| **minPts** | Jumlah minimum tetangga untuk membentuk core point |
| **Noise** | Titik DBSCAN yang tidak masuk cluster mana pun (label `-1`) |
| **Silhouette** | Ukuran pemisahan cluster, rentang -1 sampai 1; makin tinggi makin baik |
| **Davies-Bouldin** | Rasio dispersi intra-cluster terhadap jarak antar-cluster; makin rendah makin baik |
| **Calinski-Harabasz** | Rasio dispersi antar-cluster terhadap intra-cluster; makin tinggi makin baik |
| **ARI** | Adjusted Rand Index; kesesuaian dua partisi, rentang -1 sampai 1 |
| **NMI** | Normalized Mutual Information; rentang 0 sampai 1 |
| **StandardScaler** | Transformasi `(x - mean) / std` |
| **log1p** | `log(1 + x)`; meredam skewness dan outlier |
| **PCA** | Proyeksi linear ke komponen utama; dipakai untuk visualisasi 2D |
| **Proxy** | Pengganti ground truth; di sini `Channel` |
| **Sensitivity analysis** | Analisis tambahan untuk melihat ketergantungan hasil pada pilihan desain |

## 20. Ringkasan Angka Kunci

| Item | Nilai |
|---|---|
| Dataset | 440 baris × 8 kolom; 6 fitur clustering |
| Missing value | 0 |
| Duplikat | 0 |
| Varian terpilih | `raw` |
| Skor varian `raw` | 0.703075 |
| Skor varian `log1p` | 0.274412 |
| K-Means terbaik | `k=2`, silhouette 0.613694, ukuran 36/404 |
| Agglomerative terbaik | `k=2`, silhouette 0.792457, ukuran 434/6 |
| DBSCAN terpilih | `minPts=4`, `eps=0.793561` |
| DBSCAN cluster/noise | 2 cluster + 66 noise (15%) |
| DBSCAN titik evaluasi | 374 non-noise |
| DBSCAN silhouette | 0.104987 |
| Solusi final | Agglomerative `k=2` |
| Alternatif bisnis | K-Means `log1p` `k=3` |
| Alternatif silhouette | 0.258278 |
| Alternatif ukuran cluster | 145/212/83 |
| Alternatif ARI | 0.345640 |
| Stabilitas K-Means | 0.583077 ± 0.018605 |
| Runtime K-Means | 0.014014 s |
| Runtime Agglomerative | 0.002888 s |
| Runtime DBSCAN | 0.003854 s |
| Jumlah hasil | 35 file CSV/JSON |
| Jumlah figur | 20 PNG |

---

Dokumen ini menjelaskan notebook apa adanya. Jika notebook diubah, angka dan
daftar artefak di dokumen ini perlu diperbarui agar tetap sinkron.
