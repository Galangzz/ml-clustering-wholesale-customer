---
title: "Segmentasi Pelanggan Grosir dengan Perbandingan K-Means, Agglomerative Ward, dan DBSCAN"
subtitle: "Laporan Tugas Mata Kuliah Machine Learning"
date: "22 November 2026"
lang: id
---

```{=typst}
#show figure.where(kind: table): set figure(numbering: none)
```

# Abstrak

Segmentasi pelanggan membantu distributor grosir mengalokasikan stok, layanan, dan anggaran
pemasaran secara lebih tepat. Laporan ini menerapkan tiga algoritma clustering—K-Means,
Agglomerative Ward, dan DBSCAN—pada dataset Wholesale Customers (440 pelanggan, enam kategori
belanja tahunan). Dua skenario preprocessing dibandingkan: standardisasi data mentah dan
standardisasi setelah transformasi `log1p`. Pemilihan parameter dilakukan secara sistematis
dengan silhouette, Davies-Bouldin, dan Calinski-Harabasz, sedangkan `Channel` hanya dipakai
sebagai proxy validasi, bukan ground truth.

Pada data mentah, Agglomerative Ward dengan $k=2$ memperoleh silhouette tertinggi (0,7925),
diikuti K-Means $k=2$ (0,6137) dan DBSCAN (0,1050; 66 noise). Namun, solusi Agglomerative
tersebut pada dasarnya memisahkan enam pelanggan ekstrem dari 434 pelanggan lain. Solusi itu
tinggi secara geometris tetapi tidak seimbang untuk operasional. Sebagai sensitivitas bisnis,
K-Means pada data `log1p` dengan $k=3$ menghasilkan tiga segmen yang lebih seimbang
(145/212/83), silhouette 0,2583, dan ARI 0,3456 terhadap `Channel`. Segmen tersebut—pelanggan
grosir volume tinggi, Horeca yang dominan produk segar, serta Retail yang dominan grocery dan
detergen—lebih layak dijadikan dasar pilot strategi bisnis, dengan catatan bahwa validasi
eksternal tetap diperlukan.

# 1. Pendahuluan

## 1.1 Latar Belakang

Distributor grosir melayani pelanggan dengan pola belanja yang sangat beragam. Sebagian
pelanggan membeli dalam volume besar dan merata di banyak kategori; sebagian lain hanya
memusatkan belanja pada produk segar, grocery, atau deterjen. Perbedaan pola ini memengaruhi
kebutuhan stok, frekuensi pengiriman, sensitivitas harga, dan efektivitas promosi. Tanpa
segmentasi, perusahaan cenderung memperlakukan semua pelanggan dengan kebijakan yang sama,
sehingga sumber daya tidak optimal.

Clustering adalah pendekatan yang sesuai ketika label pelanggan tidak tersedia. Alih-alih
memprediksi kelas yang sudah diketahui, clustering mencari kelompok alami berdasarkan
kemiripan profil belanja. Dataset Wholesale Customers menyediakan enam kategori belanja
tahunan sehingga cocok untuk latihan segmentasi berbasis perilaku. Tantangan utamanya adalah
distribusi data yang sangat miring, skala antarfitur yang berbeda jauh, dan tidak adanya
ground truth.

Laporan ini tidak berhenti pada perbandingan angka. Setiap solusi ditafsirkan secara bisnis,
termasuk kelemahannya. Pemilihan model dengan silhouette tertinggi terbukti menghasilkan
solusi yang didominasi outlier; temuan itu sendiri menjadi bagian penting dari pembelajaran.

## 1.2 Rumusan Masalah

1. Bagaimana pengaruh pilihan preprocessing—data mentah atau `log1p`—terhadap kualitas
   clustering pada dataset yang sangat miring?
2. Bagaimana kinerja K-Means, Agglomerative Ward, dan DBSCAN ketika dibandingkan secara adil
   pada data yang sama?
3. Segmen pelanggan apa yang muncul, dan rekomendasi bisnis apa yang dapat diturunkan dari
   segmen tersebut?

## 1.3 Tujuan

1. Membandingkan dua skenario preprocessing secara kuantitatif.
2. Menentukan parameter terbaik tiap algoritma dan membandingkan kualitas, stabilitas, serta
   biaya komputasinya.
3. Menyusun profil segmen, menamai segmen secara deskriptif, dan merumuskan implikasi bisnis
   beserta keterbatasannya.

## 1.4 Batasan

- Dataset bersifat statis, hanya 440 baris, dan tidak memiliki label pelanggan sebenarnya.
- `Channel` dan `Region` bukan ground truth; keduanya hanya dipakai untuk interpretasi.
- Fitur yang dipakai untuk clustering hanya enam kategori belanja; tidak ada data margin,
  frekuensi transaksi, atau waktu.
- Analisis tidak membuktikan hubungan kausal antara segmen dan loyalitas atau profitabilitas.
- Hasil bergantung pada pilihan preprocessing, metrik, dan rentang parameter yang diuji.

## 1.5 Sistematika Laporan

Bab 2 membahas dataset dan EDA. Bab 3 merangkum landasan teori. Bab 4 menjelaskan metodologi,
termasuk aturan pemilihan parameter dan fairness. Bab 5 menyajikan hasil tuning tiap algoritma.
Bab 6 membandingkan metode dan stabilitas. Bab 7 membahas insight bisnis, termasuk alternatif
robust. Bab 8 menyimpulkan, menyebut keterbatasan, dan memberi saran. Bab 9 memuat referensi,
dan Bab 10 memuat lampiran reproduksibilitas.

# 2. Dataset dan Exploratory Data Analysis

## 2.1 Sumber dan Struktur Data

Dataset Wholesale Customers berasal dari UCI Machine Learning Repository (ID 292) dengan DOI
[10.24432/C5030X](https://doi.org/10.24432/C5030X) dan lisensi CC BY 4.0. Data berisi 440 baris
dan 8 kolom: `Channel`, `Region`, serta enam kategori belanja tahunan dalam satuan moneter.
Enam kategori tersebut adalah `Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, dan
`Delicatessen`.

`Channel` bernilai 1 untuk Horeca (hotel, restoran, kafe) dan 2 untuk Retail. `Region`
bernilai 1 untuk Lisbon, 2 untuk Oporto, dan 3 untuk wilayah lain. Kedua kolom ini tidak
digunakan dalam proses clustering; keduanya disimpan untuk memeriksa apakah segmen yang
terbentuk masuk akal secara bisnis. Perlu dicatat bahwa file CSV asli menuliskan kolom terakhir
sebagai `Delicassen`; notebook menormalkannya menjadi `Delicatessen` agar konsisten.

Pemeriksaan kualitas data menunjukkan tidak ada missing value dan tidak ada baris duplikat.
Semua kolom numerik, `Channel` hanya berisi {1, 2}, dan `Region` hanya berisi {1, 2, 3}.
Validasi ini dilakukan otomatis di notebook sebelum analisis dimulai.

## 2.2 Statistik Deskriptif

Tabel 2.1 merangkum statistik deskriptif enam fitur belanja. Rata-rata `Fresh` paling besar
(12.000,30), diikuti `Grocery` (7.951,28) dan `Milk` (5.796,27). Namun, rata-rata jauh di atas
median untuk semua fitur, tanda distribusi ekor kanan yang kuat. Sebagai contoh, `Fresh`
memiliki median 8.504 tetapi maksimum 112.151; `Delicatessen` memiliki median 965,5 tetapi
maksimum 47.943.

| Fitur | Mean | Std | Min | Median | Maks | Skewness |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 12.000,30 | 12.647,33 | 3 | 8.504,00 | 112.151 | 2,56 |
| Milk | 5.796,27 | 7.380,38 | 55 | 3.627,00 | 73.498 | 4,05 |
| Grocery | 7.951,28 | 9.503,16 | 3 | 4.755,50 | 92.780 | 3,59 |
| Frozen | 3.071,93 | 4.854,67 | 25 | 1.526,00 | 60.869 | 5,91 |
| Detergents_Paper | 2.881,49 | 4.767,85 | 3 | 816,50 | 40.827 | 3,63 |
| Delicatessen | 1.524,87 | 2.820,11 | 3 | 965,50 | 47.943 | 11,15 |

: Tabel 2.1 — Statistik deskriptif fitur belanja tahunan.

## 2.3 Distribusi dan Skewness

Semua fitur memiliki skewness positif dan besar: `Fresh` 2,56; `Milk` 4,05; `Grocery` 3,59;
`Frozen` 5,91; `Detergents_Paper` 3,63; dan `Delicatessen` 11,15. Nilai di atas 1 sudah
menunjukkan distribusi sangat miring; `Delicatessen` berada jauh di atasnya. Artinya, sebagian
besar pelanggan berbelanja dalam jumlah moderat, sementara sekelompok kecil pelanggan
berbelanja sangat besar.

Kondisi ini memiliki dua implikasi. Pertama, standardisasi saja tidak menghilangkan skewness;
ia hanya menyamakan skala. Kedua, algoritma berbasis jarak seperti K-Means dan Ward akan
memberi bobot besar pada pelanggan ekstrem karena jarak Euclidean membesar secara kuadrat.
Oleh karena itu, laporan ini membandingkan data mentah dengan transformasi `log1p`, yang
memampatkan ekor kanan tanpa membuang nilai nol.

![Distribusi enam fitur belanja. Semua fitur menunjukkan ekor kanan panjang.](figures/eda_histograms.png){width=95%}

![Boxplot fitur belanja. Titik di luar pagar boxplot mengonfirmasi banyak outlier.](figures/eda_boxplots.png){width=95%}

## 2.4 Korelasi Antarfitur

Korelasi Pearson menunjukkan dua kelompok fitur yang bergerak bersama. `Grocery` dan
`Detergents_Paper` memiliki korelasi 0,925; `Milk` dan `Grocery` 0,728; serta `Milk` dan
`Detergents_Paper` 0,662. Sebaliknya, `Fresh` hampir tidak berkorelasi dengan `Grocery`
(-0,012) dan `Detergents_Paper` (-0,102). `Frozen` berkorelasi moderat dengan `Fresh` (0,346)
dan `Delicatessen` (0,391).

Korelasi tinggi antara `Milk`, `Grocery`, dan `Detergents_Paper` wajar karena ketiganya sering
dibeli bersama oleh rumah tangga dan retailer. Bagi clustering berbasis jarak, korelasi ini
berarti informasi ketiga fitur sebagian tumpang tindih; jarak Euclidean akan memberi bobot
berlebih pada dimensi grocery. Ini bukan kesalahan, tetapi perlu disadari saat menafsirkan
segitiga grocery–milk–detergen sebagai satu pola belanja, bukan tiga sinyal independen.

![Matriks korelasi enam fitur belanja.](figures/eda_correlation.png){width=75%}

## 2.5 Channel dan Region

Dari 440 pelanggan, 298 (67,7%) merupakan Horeca dan 142 (32,3%) Retail. Berdasarkan region,
77 pelanggan (17,5%) berasal dari Lisbon, 47 (10,7%) dari Oporto, dan 316 (71,8%) dari wilayah
lain. Tabel 2.2 menunjukkan sebaran silang; mayoritas pelanggan Horeca maupun Retail berada di
region 3.

| Channel | Region 1 | Region 2 | Region 3 | Total |
|---|---:|---:|---:|---:|
| 1 — Horeca | 59 | 28 | 211 | 298 |
| 2 — Retail | 18 | 19 | 105 | 142 |
| **Total** | **77** | **47** | **316** | **440** |

: Tabel 2.2 — Sebaran pelanggan menurut Channel dan Region.

Sebaran ini penting untuk dua alasan. Pertama, `Channel` tidak seimbang, sehingga ARI dan NMI
terhadap `Channel` tidak boleh dibaca sebagai akurasi klasifikasi. Kedua, region 3 mendominasi
hampir tiga per empat data; klaim tentang perbedaan regional harus hati-hati karena ukuran
sampel Lisbon dan Oporto kecil.

![Distribusi Channel dan Region.](figures/eda_channel_region.png){width=80%}

## 2.6 Implikasi untuk Preprocessing

EDA menunjukkan tiga hal yang harus ditangani: skala antarfitur berbeda jauh, distribusi sangat
miring, dan adanya outlier ekstrem. Standardisasi wajib agar `Fresh` yang bernilai puluhan ribu
tidak mendominasi `Detergents_Paper` yang bernilai ratusan. Transformasi `log1p` diuji sebagai
alternatif karena dapat mengurangi pengaruh ekor kanan. Namun, transformasi ini juga
memperkecil jarak antarobservasi, sehingga silhouette bisa turun meskipun segmen menjadi lebih
seimbang. Trade-off inilah yang dibahas pada Bab 5 dan Bab 7.

# 3. Landasan Teori

## 3.1 Clustering

Clustering adalah pengelompokan objek tanpa label sehingga objek dalam satu kelompok lebih
mirip satu sama lain daripada objek di kelompok lain. Karena tidak ada label, kualitas cluster
dinilai dengan metrik internal (kohesi dan separasi) atau, bila ada label proxy, metrik
eksternal. Tidak ada satu algoritma yang unggul untuk semua bentuk data; pilihan algoritma
harus mempertimbangkan bentuk cluster, sensitivitas parameter, dan tujuan bisnis.

## 3.2 K-Means

K-Means mempartisi data menjadi $K$ cluster dengan meminimalkan jumlah kuadrat jarak titik ke
centroid:

$$
J = \sum_{k=1}^{K} \sum_{x \in C_k} \lVert x - \mu_k \rVert^2 .
$$

Algoritma Lloyd bekerja bergantian antara menetapkan titik ke centroid terdekat dan
memperbarui centroid sebagai rata-rata anggota. K-Means efisien untuk data berukuran sedang,
tetapi memiliki asumsi cluster berbentuk bola dan ukuran relatif seimbang. Inisialisasi
berulang (`n_init`) diperlukan karena hasil dapat bergantung pada centroid awal. Pemilihan $K$
umumnya menggunakan elbow, silhouette, atau kriteria lain.

## 3.3 Agglomerative Ward

Agglomerative clustering bersifat hierarkis: setiap observasi dimulai sebagai cluster sendiri,
lalu dua cluster terdekat digabung berulang sampai tersisa $K$ cluster. Ward memilih penggabungan
yang paling sedikit menambah jumlah kuadrat dalam cluster (within-cluster sum of squares).
Hasilnya dapat divisualisasikan sebagai dendrogram. Ward tidak memerlukan inisialisasi acak dan
cocok untuk cluster yang relatif kompak, tetapi kompleksitasnya lebih tinggi dan keputusan
penggabungan tidak dapat dibatalkan.

## 3.4 DBSCAN

DBSCAN mendefinisikan cluster sebagai daerah padat yang dipisahkan oleh daerah jarang. Sebuah
titik menjadi core point jika memiliki sedikitnya `min_samples` tetangga dalam radius `eps`.
Titik yang tidak reachable dari core point diberi label noise (-1). DBSCAN dapat menemukan
cluster berbentuk arbitrer dan tidak memerlukan jumlah cluster di awal, tetapi sangat sensitif
terhadap `eps` dan `min_samples`. Pada data dengan kepadatan tidak seragam, satu nilai `eps`
sering gagal: terlalu kecil menghasilkan banyak noise, terlalu besar menggabungkan cluster.

## 3.5 Metrik Internal

**Silhouette** mengukur seberapa mirip suatu titik dengan clusternya sendiri dibanding cluster
terdekat:

$$
s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}},
$$

dengan $a(i)$ jarak rata-rata ke anggota cluster sendiri dan $b(i)$ jarak rata-rata ke cluster
tetangga terdekat. Nilai berkisar -1 sampai 1; semakin tinggi semakin baik.

**Davies-Bouldin** adalah rata-rata rasio dispersi intra-cluster terhadap jarak antar-centroid.
Semakin kecil semakin baik.

**Calinski-Harabasz** adalah rasio dispersi antar-cluster terhadap dispersi intra-cluster,
dinormalisasi oleh derajat kebebasan. Semakin besar semakin baik.

Ketiga metrik memiliki bias. Silhouette cenderung menyukai cluster yang terpisah jelas dan
dapat memberi nilai tinggi pada pemisahan outlier. Davies-Bouldin dan Calinski-Harabasz juga
dipengaruhi bentuk dan ukuran cluster. Karena itu, metrik internal tidak boleh dibaca tanpa
inspeksi profil dan ukuran cluster.

## 3.6 Metrik Eksternal Proxy

`Channel` bukan ground truth segmentasi, tetapi dapat dipakai sebagai proxy untuk memeriksa
apakah cluster selaras dengan jenis pelanggan. Adjusted Rand Index (ARI) mengukur kesamaan dua
partisi setelah koreksi kesempatan; nilainya sekitar 0 untuk kesepakatan acak dan 1 untuk
kesepakatan sempurna. Normalized Mutual Information (NMI) mengukur informasi bersama yang
dinormalisasi antara 0 dan 1. Pada laporan ini, ARI/NMI hanya dilaporkan sebagai diagnostik,
bukan dasar pemilihan model.

## 3.7 Preprocessing

Standardisasi mengubah setiap fitur menjadi rata-rata 0 dan simpangan baku 1:

$$
z_{ij} = \frac{x_{ij} - \bar{x}_j}{s_j}.
$$

Transformasi `log1p` didefinisikan sebagai $\log(1+x)$. Transformasi ini mempertahankan nilai
nol, memampatkan nilai besar, dan mengurangi skewness. Pada data belanja, `log1p` membuat
perbedaan antara pelanggan kecil dan menengah lebih terlihat, tetapi juga memperkecil jarak
absolut antar pelanggan besar.

# 4. Metodologi

## 4.1 Alur Eksperimen

Seluruh eksperimen dijalankan di satu notebook, `main.ipynb`, dari atas ke bawah. Tabel 4.1
merangkum tahapannya.

| Tahap | Kegiatan | Artefak utama |
|---|---|---|
| E0 | EDA dan validasi data | `eda_*.csv`, empat figur EDA |
| E1 | Perbandingan `raw` vs `log1p` | `preprocessing_comparison.csv`, `preprocessing_selection.json` |
| E2 | Tuning K-Means | `kmeans_tuning.csv`, `kmeans_selected.json`, dua figur |
| E3 | Tuning Agglomerative Ward | `agglomerative_tuning.csv`, `agglomerative_selected.json`, dua figur |
| E4 | Tuning DBSCAN | `dbscan_tuning.csv`, `dbscan_selected.json`, dua figur |
| E5 | Perbandingan head-to-head | `comparison.csv`, `comparison_matched_k.csv`, satu figur |
| E6 | Stabilitas K-Means | `stability_metrics.csv`, `stability_ari_matrix.csv`, dua figur |
| E7 | Profiling dan insight | profil cluster, crosstab, nama segmen, alternatif robust |
| E8 | Visualisasi final dan ringkasan | `pca_clusters.png`, `summary.json` |

: Tabel 4.1 — Alur eksperimen E0–E8.

## 4.2 Data dan Fitur

Data dimuat dari `data/raw/wholesale_customers.csv`. Jika file belum ada, notebook mengunduh
langsung dari UCI dan menulisnya secara atomik (file sementara lalu `replace`) agar tidak
menyisakan CSV parsial. Validasi memeriksa shape (440, 8), nama kolom, missing value, tipe
numerik, dan domain `Channel`/`Region`.

Enam fitur belanja digunakan untuk clustering. `Channel` dan `Region` tidak ikut dalam matriks
fitur; keduanya hanya ditempelkan setelah cluster terbentuk untuk keperluan interpretasi.

## 4.3 Dua Skenario Preprocessing

Skenario A menggunakan data mentah lalu `StandardScaler`. Skenario B menerapkan `log1p` lebih
dahulu, lalu `StandardScaler`. Keduanya diuji dengan K-Means dan Agglomerative pada
$k = 2, \ldots, 10$. Untuk setiap varian dan algoritma, diambil silhouette terbaik, lalu
dihitung rata-rata kedua algoritma. Varian dengan rata-rata tertinggi dipilih; jika selisihnya
kurang dari 0,02, `log1p` dipilih sebagai preferensi konservatif karena lebih tahan outlier.

Hasil aturan ini adalah varian `raw` dengan rata-rata 0,7031, jauh di atas `log1p` 0,2744.
Varian `raw` kemudian dipakai untuk seluruh tuning berikutnya. Konsekuensi dan kritik atas
pilihan ini dibahas di Bab 5 dan Bab 7.

## 4.4 Tuning Parameter

**K-Means.** Grid $k = 2, \ldots, 10$ dengan `n_init=20`, `max_iter=300`, dan
`random_state=42`. Untuk setiap $k$ dicatat inertia, silhouette, Davies-Bouldin, dan
Calinski-Harabasz. $k$ terbaik dipilih berdasarkan silhouette tertinggi.

**Agglomerative Ward.** Grid $k = 2, \ldots, 10$ dengan `linkage="ward"` dan metrik Euclidean.
$k$ terbaik dipilih berdasarkan silhouette tertinggi. Dendrogram dibuat dari matriks linkage
Ward untuk melihat struktur hierarkis.

**DBSCAN.** Untuk setiap `min_samples` di {4, 5, 6, 8, 10}, dihitung jarak ke tetangga ke-$k$
menggunakan `NearestNeighbors`. Kandidat `eps` diambil dari persentil 80, 85, 90, dan 95 dari
distribusi jarak tersebut, menghasilkan 20 kombinasi. Konfigurasi dianggap layak jika
menghasilkan sedikitnya dua cluster dan proporsi noise tidak lebih dari 30%. Di antara yang
layak, silhouette tertinggi dipilih. Jika tidak ada yang layak, DBSCAN dinyatakan tidak cocok.

## 4.5 Aturan Pemilihan Solusi Final

Solusi final dipilih dari konfigurasi terbaik K-Means, Agglomerative, dan DBSCAN (jika layak)
dengan silhouette tertinggi dan $n_{\text{cluster}} \ge 2$. Aturan ini sengaja ditetapkan
sebelum melihat hasil agar tidak terjadi cherry-picking. Aturan tersebut memilih Agglomerative
$k=2$ pada data `raw`.

Namun, aturan berbasis silhouette memiliki kelemahan yang muncul pada data ini: memisahkan
enam pelanggan ekstrem menghasilkan silhouette sangat tinggi. Karena itu, laporan ini
menambahkan analisis sensitivitas E7.2—K-Means pada `log1p` dengan $k=3$—sebagai alternatif
yang lebih seimbang untuk kebutuhan bisnis. Alternatif ini dilaporkan terpisah dan tidak
mengubah solusi final menurut aturan utama.

## 4.6 Fairness Perbandingan

Perbandingan dilakukan secara adil dengan empat cara. Pertama, semua algoritma memakai matriks
fitur yang sama pada varian preprocessing yang sama. Kedua, rentang $k$ untuk K-Means dan
Agglomerative identik. Ketiga, metrik internal dihitung dengan fungsi yang sama; untuk DBSCAN,
titik noise dikeluarkan dari perhitungan metrik dan proporsi noise dilaporkan terpisah.
Keempat, runtime diukur dengan `time.perf_counter()` pada mesin yang sama.

Perbandingan tetap memiliki batas. K-Means dan Agglomerative dioptimalkan untuk partisi
berbasis jarak, sedangkan DBSCAN dioptimalkan untuk kepadatan; satu nilai `eps` belum tentu
cocok untuk semua skala cluster. Runtime juga hanya satu kali pengukuran, sehingga bersifat
indikatif, bukan benchmark statistik.

## 4.7 Reproduksibilitas

Semua operasi stokastik memakai `random_state=42`. Notebook menulis setiap tabel ke
`reports/results/` dan setiap figur ke `reports/figures/` pada 300 dpi. Dependensi tercantum
di `requirements.txt`. Pembaca dapat menjalankan ulang notebook dari atas untuk mereproduksi
seluruh angka dan gambar. Tidak ada pemisahan train/test karena analisis bersifat unsupervised
dan tidak ada model prediktif yang dievaluasi pada data baru.

# 5. Hasil Eksperimen

## 5.1 E1 — Perbandingan Preprocessing

Tabel 5.1 merangkum silhouette terbaik per varian dan algoritma. Pada data `raw`,
Agglomerative mencapai 0,7925 dan K-Means 0,6137, dengan rata-rata 0,7031. Pada `log1p`,
K-Means mencapai 0,2903 dan Agglomerative 0,2585, dengan rata-rata 0,2744. Selisih rata-rata
0,4287 jauh di atas ambang 0,02, sehingga `raw` terpilih.

| Varian | K-Means terbaik | Agglomerative terbaik | Rata-rata | Keputusan |
|---|---:|---:|---:|---|
| raw | 0,6137 ($k=2$) | 0,7925 ($k=2$) | **0,7031** | **Dipilih** |
| log1p | 0,2903 ($k=2$) | 0,2585 ($k=2$) | 0,2744 | Tidak dipilih |

: Tabel 5.1 — Silhouette terbaik per varian preprocessing.

Angka ini perlu dibaca dengan hati-hati. Silhouette `raw` yang tinggi bukan berarti segmentasi
`raw` lebih baik secara bisnis. Pada data mentah, enam pelanggan dengan belanja ekstrem berada
sangat jauh dari massa utama, sehingga pemisahan mereka menghasilkan silhouette tinggi.
Transformasi `log1p` memperkecil jarak tersebut dan menurunkan silhouette, tetapi menghasilkan
cluster yang lebih seimbang. Dengan kata lain, metrik internal menghukum transformasi yang
justru membantu interpretasi.

![Silhouette versus k untuk kedua varian preprocessing pada K-Means dan Agglomerative.](figures/preprocessing_silhouette.png){width=95%}

## 5.2 E2 — Tuning K-Means

Tabel 5.2 menunjukkan hasil K-Means pada data `raw`. Silhouette tertinggi dicapai pada $k=2$
(0,6137), kemudian turun tajam pada $k=3$ (0,5483) dan $k=4$ (0,3485). Inertia terus menurun
seiring bertambahnya $k$, seperti yang diharapkan; elbow tidak terlalu tajam, tetapi penurunan
terbesar terjadi antara $k=2$ dan $k=3$.

| k | Inertia | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---:|---:|---:|---:|---:|
| 2 | 1.954,65 | **0,6137** | 1,1330 | 153,57 |
| 3 | 1.608,43 | 0,5483 | 0,9279 | 140,14 |
| 4 | 1.317,84 | 0,3485 | 1,1475 | 145,81 |
| 5 | 1.058,77 | 0,3690 | 0,9125 | 162,41 |
| 6 | 915,74 | 0,3782 | 0,7918 | 163,44 |
| 7 | 822,72 | 0,3035 | 0,8877 | 159,41 |
| 8 | 737,39 | 0,3201 | 0,9014 | 159,24 |
| 9 | 661,45 | 0,3090 | 0,9407 | 161,15 |
| 10 | 605,92 | 0,3112 | 0,8702 | 160,39 |

: Tabel 5.2 — Hasil tuning K-Means pada data `raw`.

Menariknya, Davies-Bouldin dan Calinski-Harabasz tidak sepakat dengan silhouette. Davies-Bouldin
terendah ada pada $k=6$ (0,7918), sedangkan Calinski-Harabasz tertinggi juga pada $k=6$
(163,44). Ini menunjukkan bahwa $k=2$ unggul dalam separasi rata-rata, tetapi $k=6$ lebih baik
dalam rasio dispersi. Perbedaan ini wajar karena setiap metrik memiliki definisi berbeda.
Aturan yang ditetapkan di awal tetap memilih $k=2$ berdasarkan silhouette.

Pada $k=2$, K-Means membagi data menjadi 36 pelanggan berbelanja tinggi dan 404 pelanggan
lainnya. Ukuran ini lebih seimbang daripada Agglomerative, tetapi tetap memisahkan kelompok
belanja besar, bukan segmen perilaku yang halus.

![Elbow K-Means. Penurunan inertia melandai setelah k=3.](figures/kmeans_elbow.png){width=70%}

![Silhouette K-Means versus k. Puncak tunggal di k=2.](figures/kmeans_silhouette.png){width=70%}

## 5.3 E3 — Tuning Agglomerative Ward

Tabel 5.3 menunjukkan hasil Agglomerative Ward. Polanya jauh lebih ekstrem: $k=2$ mencapai
0,7925, lalu anjlok ke 0,2646 pada $k=3$ dan tetap di kisaran 0,23–0,28 untuk $k$ yang lebih
besar. Penurunan sebesar 0,528 ini menandakan bahwa struktur dua cluster sangat dominan.
Dendrogram mengonfirmasi adanya pemisahan awal yang sangat panjang sebelum cluster berikutnya
terbentuk.

| k | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---:|---:|---:|---:|
| 2 | **0,7925** | 0,9086 | 105,44 |
| 3 | 0,2646 | 1,2845 | 111,15 |
| 4 | 0,2670 | 0,9245 | 120,13 |
| 5 | 0,2399 | 0,9727 | 128,65 |
| 6 | 0,2342 | 1,0100 | 132,23 |
| 7 | 0,2441 | 0,9263 | 141,09 |
| 8 | 0,2520 | 1,0321 | 143,89 |
| 9 | 0,2720 | 0,9817 | 145,77 |
| 10 | 0,2795 | 0,8777 | 148,21 |

: Tabel 5.3 — Hasil tuning Agglomerative Ward pada data `raw`.

Pada $k=2$, Agglomerative memisahkan 6 pelanggan dari 434 pelanggan lain. Ini adalah inti dari
temuan laporan: silhouette 0,7925 sebagian besar berasal dari enam titik yang sangat jauh,
bukan dari struktur dua segmen yang seimbang. Davies-Bouldin terendah justru pada $k=10$
(0,8777) dan Calinski-Harabasz tertinggi pada $k=10$ (148,21), tetapi silhouette memilih $k=2$.
Sekali lagi, metrik yang berbeda memberi kesimpulan yang berbeda.

![Dendrogram Agglomerative Ward. Pemisahan awal yang panjang menunjukkan dominasi kelompok ekstrem.](figures/agglomerative_dendrogram.png){width=95%}

![Silhouette Agglomerative versus k. Puncak sangat tajam di k=2.](figures/agglomerative_silhouette.png){width=70%}

## 5.4 E4 — Tuning DBSCAN

Dari 20 kombinasi `min_samples` dan `eps`, hanya empat kombinasi dengan `min_samples=4` yang
menghasilkan lebih dari satu cluster. Kombinasi lain menghasilkan satu cluster besar dengan
noise antara 13 dan 60 titik. Tabel 5.4 menunjukkan keempat kombinasi `min_samples=4`.

| minPts | eps | n_cluster | Noise | Noise ratio | Silhouette |
|---:|---:|---:|---:|---:|---:|
| 4 | 0,7936 | **2** | 66 | 15,0% | **0,1050** |
| 4 | 0,9190 | 1 | 48 | 10,9% | — |
| 4 | 1,2012 | 1 | 37 | 8,4% | — |
| 4 | 1,7414 | 1 | 15 | 3,4% | — |

: Tabel 5.4 — Empat konfigurasi DBSCAN dengan `min_samples=4`.

Konfigurasi terpilih adalah `minPts=4`, `eps=0,7936`, dengan 2 cluster, 66 noise (15,0%),
silhouette 0,1050, Davies-Bouldin 1,1088, dan Calinski-Harabasz 4,461. Nilai Calinski-Harabasz
yang sangat rendah menunjukkan bahwa dua cluster DBSCAN tidak terpisah baik dalam ruang
fitur; noise 15% juga cukup besar. Meskipun lolos aturan kelayakan (`n_cluster >= 2` dan
noise <= 30%), DBSCAN tidak kompetitif secara kualitas.

Penyebabnya adalah kepadatan data yang tidak seragam. Pada `eps` kecil, DBSCAN menemukan dua
kelompok padat tetapi membuang 66 titik sebagai noise. Pada `eps` yang lebih besar, semua titik
bergabung menjadi satu cluster. Tidak ada nilai `eps` tunggal yang memisahkan segmen secara
bersih. Ini adalah keterbatasan umum DBSCAN pada data dengan skala dan kepadatan bervariasi.

![k-distance plot untuk beberapa nilai minPts. Kurva membantu memilih kandidat eps.](figures/dbscan_kdistance.png){width=80%}

![Sweep eps pada minPts=4. Hanya satu titik yang menghasilkan dua cluster.](figures/dbscan_eps_sweep.png){width=80%}

## 5.5 Ringkasan Hasil Eksperimen

Secara ringkas, varian `raw` menang menurut aturan silhouette, K-Means dan Agglomerative
memilih $k=2$, dan DBSCAN hanya layak secara teknis dengan kualitas rendah. Tiga temuan penting
muncul:

1. **Metrik internal tidak netral.** Silhouette tinggi pada data mentah terutama disebabkan
   pemisahan outlier, bukan struktur segmen yang seimbang.
2. **Pilihan $k$ tidak stabil antar-metrik.** K-Means $k=6$ unggul pada Davies-Bouldin dan
   Calinski-Harabasz, sedangkan $k=2$ unggul pada silhouette. Agglomerative $k=10$ unggul pada
   dua metrik lain, tetapi silhouette memilih $k=2$.
3. **DBSCAN tidak cocok untuk data ini.** Hanya satu konfigurasi yang menghasilkan dua cluster,
   dengan noise 15% dan silhouette 0,1050.

# 6. Perbandingan Metode

## 6.1 Head-to-Head

Tabel 6.1 membandingkan kualitas internal konfigurasi terbaik tiap algoritma. Agglomerative
memiliki silhouette tertinggi (0,7925) dan Davies-Bouldin terendah (0,9086), tetapi
Calinski-Harabasz lebih rendah (105,44) daripada K-Means (153,57). DBSCAN jauh tertinggal pada
semua metrik internal.

| Algoritma | Parameter | Cluster | Noise | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---:|---:|---:|---:|---:|
| K-Means | $k=2$ | 2 | 0 | 0,6137 | 1,1330 | 153,57 |
| Agglomerative | $k=2$ | 2 | 0 | **0,7925** | **0,9086** | 105,44 |
| DBSCAN | minPts=4, eps=0,7936 | 2 | 66 | 0,1050 | 1,1088 | 4,46 |

: Tabel 6.1 — Perbandingan metrik internal konfigurasi terbaik tiap algoritma.

| Algoritma | Parameter | ARI | NMI | Runtime (s) |
|---|---|---:|---:|---:|
| K-Means | $k=2$ | 0,1673 | 0,1537 | 0,0116 |
| Agglomerative | $k=2$ | 0,0226 | 0,0220 | **0,0026** |
| DBSCAN | minPts=4, eps=0,7936 | -0,0120 | 0,0113 | 0,0039 |

: Tabel 6.2 — Metrik eksternal proxy dan runtime konfigurasi terbaik.

Runtime Agglomerative paling rendah (0,0026 detik), diikuti DBSCAN (0,0039 detik) dan K-Means
(0,0116 detik). K-Means lebih lambat karena `n_init=20` menjalankan 20 inisialisasi. Pada
$n=440$, perbedaan ini tidak material; untuk data yang jauh lebih besar, kompleksitas
Agglomerative $O(n^2)$ akan menjadi kendala, sedangkan K-Means tetap relatif murah.

## 6.2 Perbandingan Matched-k

Karena K-Means dan Agglomerative sama-sama memilih $k=2$, perbandingan matched-k identik dengan
Tabel 6.1. Pada $k$ yang sama, Agglomerative unggul pada silhouette dan Davies-Bouldin,
sedangkan K-Means unggul pada Calinski-Harabasz dan ARI terhadap `Channel`. ARI K-Means
(0,1673) jauh lebih tinggi daripada Agglomerative (0,0226), meskipun silhouette-nya lebih
rendah.

Perbedaan ini penting: Agglomerative memisahkan enam outlier, sedangkan K-Means memisahkan 36
pelanggan berbelanja tinggi. `Channel` lebih selaras dengan pemisahan 36 pelanggan daripada
enam pelanggan. Ini bukan bukti bahwa K-Means "lebih benar", karena `Channel` hanya proxy,
tetapi menunjukkan bahwa metrik internal dan metrik eksternal dapat memberi peringkat yang
berlawanan. Untuk tujuan bisnis, keselarasan dengan `Channel` adalah sinyal yang relevan.

## 6.3 Stabilitas K-Means

Uji stabilitas menjalankan K-Means $k=2$ pada 10 seed (42–51). Tabel 6.3 merangkum hasilnya.
Silhouette rata-rata 0,5831 dengan simpangan baku 0,0186; Davies-Bouldin 1,1286 ± 0,0473; dan
Calinski-Harabasz 153,70 ± 0,09. Nilai Calinski-Harabasz sangat stabil, sedangkan silhouette
sedikit bervariasi karena batas cluster bergeser.

| Metrik | Mean | Std | Min | Maks |
|---|---:|---:|---:|---:|
| Silhouette | 0,5831 | 0,0186 | 0,5626 | 0,6137 |
| Davies-Bouldin | 1,1286 | 0,0473 | 1,0725 | 1,1824 |
| Calinski-Harabasz | 153,6955 | 0,0888 | 153,5574 | 153,7622 |

: Tabel 6.3 — Ringkasan stabilitas K-Means pada 10 seed.

Pairwise ARI antar-10 solusi memiliki rata-rata 0,8986, minimum 0,8013, dan maksimum 1,0000.
Artinya, solusi K-Means cukup stabil tetapi tidak identik: beberapa seed menghasilkan batas
cluster yang sedikit berbeda. Untuk aplikasi bisnis, perbedaan ini perlu diantisipasi dengan
menetapkan seed produksi atau menjalankan konsensus clustering.

![Distribusi metrik K-Means pada 10 seed.](figures/stability_metrics.png){width=95%}

![Pairwise ARI antar-10 seed K-Means. Nilai mendekati 1 berarti partisi hampir sama.](figures/stability_ari.png){width=70%}

## 6.4 Kapan Tiap Algoritma Unggul

Berdasarkan hasil, K-Means unggul ketika cluster relatif bulat, ukuran tidak terlalu ekstrem,
dan kecepatan penting. Agglomerative Ward unggul ketika struktur hierarkis ingin diperiksa dan
tidak ada inisialisasi acak, tetapi rentan terhadap outlier dan mahal untuk data besar. DBSCAN
unggul ketika cluster berbentuk arbitrer dan noise perlu diidentifikasi, asalkan kepadatan data
seragam dan `eps` dapat dipilih dengan baik.

Pada dataset ini, tidak ada algoritma yang menghasilkan segmentasi bisnis yang ideal dengan
data mentah. K-Means dan Agglomerative sama-sama memisahkan kelompok belanja ekstrem; DBSCAN
membuang terlalu banyak titik atau menggabungkan semua. Alternatif `log1p` + K-Means $k=3$
pada Bab 7 menunjukkan bahwa preprocessing yang lebih tahan outlier dapat menghasilkan segmen
yang lebih seimbang, dengan kompromi pada silhouette.

## 6.5 Ancaman terhadap Validitas

Pertama, silhouette dan metrik internal lainnya mengasumsikan cluster yang relatif kompak dan
terpisah; data belanja tidak sepenuhnya memenuhi asumsi itu. Kedua, `Channel` hanya proxy dan
tidak menangkap intensitas belanja atau margin. Ketiga, ukuran sampel 440 membatasi stabilitas
estimasi, terutama untuk segmen kecil. Keempat, runtime hanya diukur sekali sehingga tidak
mencerminkan variasi sistem. Kelima, pemilihan `eps` dari persentil k-distance adalah
heuristik, bukan optimasi menyeluruh.

# 7. Insight Bisnis

## 7.1 Solusi Final Menurut Aturan Utama

Aturan silhouette memilih Agglomerative Ward $k=2$ pada data `raw`. Solusi ini memiliki dua
cluster: cluster 0 berisi 434 pelanggan dan cluster 1 berisi 6 pelanggan. Profil rata-rata
ditunjukkan pada Tabel 7.1 dan median pada Tabel 7.2.

| Fitur | Cluster 0 (n=434) | Cluster 1 (n=6) | Rasio cluster 1 / rata-rata keseluruhan |
|---|---:|---:|---:|
| Fresh | 11.786,33 | 27.477,00 | 2,29x |
| Milk | 5.274,43 | 43.542,17 | 7,51x |
| Grocery | 7.306,52 | 54.588,50 | 6,87x |
| Frozen | 2.999,85 | 8.285,67 | 2,70x |
| Detergents_Paper | 2.575,45 | 25.018,33 | 8,68x |
| Delicatessen | 1.404,28 | 10.247,00 | 6,72x |

: Tabel 7.1 — Profil rata-rata belanja per cluster pada solusi final Agglomerative $k=2$.

| Fitur | Cluster 0 (n=434) | Cluster 1 (n=6) |
|---|---:|---:|
| Fresh | 8.257,50 | 29.433,50 |
| Milk | 3.607,50 | 45.073,50 |
| Grocery | 4.725,00 | 57.584,50 |
| Frozen | 1.526,00 | 2.140,00 |
| Detergents_Paper | 811,00 | 25.436,00 |
| Delicatessen | 960,50 | 2.480,50 |

: Tabel 7.2 — Profil median belanja per cluster pada solusi final.

Cluster 1 berbelanja jauh lebih besar di semua kategori, dengan rasio tertinggi pada
`Detergents_Paper` (8,68x), `Milk` (7,51x), dan `Grocery` (6,87x). Rata-rata total belanja
cluster 1 adalah 169.160 per pelanggan, dibandingkan 31.347 untuk cluster 0 dan 33.226 untuk
rata-rata keseluruhan. Dengan demikian, setiap pelanggan di cluster 1 berbelanja sekitar 5,1
kali rata-rata.

Meskipun hanya 6 pelanggan, cluster 1 menyumbang 1.014.957 atau 6,9% dari total belanja,
sedangkan 434 pelanggan lain menyumbang 13.604.543 atau 93,1%. Angka ini menunjukkan bahwa
cluster 1 adalah kelompok bernilai tinggi, tetapi ukurannya terlalu kecil untuk disebut
"segmen". Mereka lebih tepat diperlakukan sebagai akun kunci atau kandidat pemeriksaan
anomali.

| Cluster | Horeca (Channel 1) | Retail (Channel 2) | Total |
|---|---:|---:|---:|
| 0 | 297 | 137 | 434 |
| 1 | 1 | 5 | 6 |

: Tabel 7.3 — Crosstab cluster final terhadap Channel.

| Cluster | Lisbon | Oporto | Other | Total |
|---|---:|---:|---:|---:|
| 0 | 77 | 46 | 311 | 434 |
| 1 | 0 | 1 | 5 | 6 |

: Tabel 7.4 — Crosstab cluster final terhadap Region.

Lima dari enam pelanggan cluster 1 adalah Retail, dan lima dari enam berada di region 3.
Pola ini konsisten dengan gagasan bahwa pembelian besar didominasi retailer besar, tetapi
sampelnya terlalu kecil untuk disimpulkan secara kuat.

![PCA 2D solusi final Agglomerative. Enam pelanggan cluster 1 terpisah jauh dari massa utama.](figures/pca_clusters.png){width=80%}

![Heatmap profil rata-rata cluster final dalam satuan asli.](figures/cluster_profile_heatmap.png){width=80%}

![Boxplot fitur per cluster final. Cluster 1 memiliki sebaran yang sangat lebar meskipun hanya enam titik.](figures/cluster_boxplots.png){width=95%}

## 7.2 Interpretasi Solusi Final

Solusi final bukan segmentasi yang dapat langsung dipakai untuk kampanye massal. Ia mengatakan
bahwa data memiliki enam pelanggan ekstrem yang berbeda dari hampir semua pelanggan lain.
Tindakan yang masuk akal adalah:

- **Verifikasi data.** Periksa apakah enam pelanggan tersebut adalah entitas nyata, bukan
  kesalahan pencatatan atau duplikasi tersembunyi.
- **Kelola sebagai akun kunci.** Jika valid, mereka layak mendapat manajer akun, kontrak harga
  khusus, dan prioritas pasokan.
- **Jangan generalisasi.** Kebijakan untuk enam pelanggan tidak boleh diterapkan ke 434
  pelanggan lain.

Dengan kata lain, solusi ini berguna sebagai detektor outlier dan alat prioritisasi akun, bukan
sebagai peta segmen pasar. Keterbatasan ini perlu dinyatakan terbuka agar pembaca tidak
menafsirkan silhouette 0,7925 sebagai bukti segmentasi yang sempurna.

## 7.3 Alternatif Robust: K-Means `log1p` dengan $k=3$

Untuk kebutuhan bisnis, laporan ini menguji alternatif yang lebih tahan outlier: K-Means pada
data `log1p` dengan $k=3$. Alternatif ini bukan solusi final menurut aturan utama, tetapi
relevan sebagai sensitivitas. Tabel 7.5 merangkum metriknya.

| Algoritma | Varian | k | Cluster | Silhouette | Davies-Bouldin | Calinski-Harabasz | ARI | NMI |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| K-Means | log1p | 3 | 3 | 0,2583 | 1,3482 | 152,84 | 0,3456 | 0,2968 |

: Tabel 7.5 — Metrik alternatif robust K-Means `log1p` $k=3$.

Silhouette alternatif (0,2583) jauh lebih rendah daripada solusi final (0,7925), tetapi ARI
terhadap `Channel` lebih tinggi (0,3456 vs 0,0226). Artinya, alternatif ini kurang "bersih"
secara geometris, tetapi lebih selaras dengan jenis pelanggan. Ukuran clusternya juga jauh
lebih seimbang: 145, 212, dan 83 pelanggan.

| Fitur | Cluster 0 (n=145) | Cluster 1 (n=212) | Cluster 2 (n=83) |
|---|---:|---:|---:|
| Fresh | 17.182,39 | 11.992,59 | 2.966,93 |
| Milk | 10.658,08 | 1.995,43 | 7.010,90 |
| Grocery | 13.380,98 | 2.496,92 | 12.397,28 |
| Frozen | 4.181,11 | 3.277,84 | 608,28 |
| Detergents_Paper | 5.003,64 | 425,91 | 5.446,23 |
| Delicatessen | 2.867,22 | 892,50 | 795,00 |

: Tabel 7.6 — Profil rata-rata alternatif robust K-Means `log1p` $k=3$.

| Cluster | Horeca (Channel 1) | Retail (Channel 2) | Total |
|---|---:|---:|---:|
| 0 | 56 | 89 | 145 |
| 1 | 209 | 3 | 212 |
| 2 | 33 | 50 | 83 |

: Tabel 7.7 — Crosstab alternatif robust terhadap Channel.

| Cluster | n | Total belanja | Pangsa belanja | Rata-rata belanja per pelanggan |
|---|---:|---:|---:|---:|
| 0 | 145 | 7.724.645 | 52,8% | 53.273 |
| 1 | 212 | 4.469.212 | 30,6% | 21.081 |
| 2 | 83 | 2.425.643 | 16,6% | 29.225 |

: Tabel 7.8 — Pangsa belanja alternatif robust.

Berdasarkan profil dan crosstab, segmen dapat dinamai sebagai berikut.

- **Cluster 0 — Pelanggan grosir volume tinggi (145 pelanggan, 52,8% belanja).** Rata-rata
  semua kategori di atas 1,2x rata-rata keseluruhan. Ini adalah pelanggan bernilai tinggi yang
  membeli banyak di hampir semua lini. Mereka layak mendapat prioritas pasokan, harga
  kontraktual, dan layanan akun.
- **Cluster 1 — Horeca fresh-heavy (212 pelanggan, 30,6% belanja).** 99% pelanggan adalah
  Horeca. Belanja `Fresh` mendekati rata-rata, tetapi `Milk`, `Grocery`, dan
  `Detergents_Paper` sangat rendah. Fokus kebutuhan mereka adalah kesegaran, rantai dingin,
  pengiriman sering, dan paket fresh–frozen.
- **Cluster 2 — Retail grocery & detergen heavy (83 pelanggan, 16,6% belanja).** 60%
  pelanggan adalah Retail. `Grocery`, `Milk`, dan `Detergents_Paper` tinggi, sedangkan `Fresh`
  sangat rendah. Mereka cocok untuk promosi produk rumah tangga, paket grocery, dan bundling
  deterjen.

![PCA 2D alternatif robust K-Means log1p k=3. Tiga segmen terlihat lebih seimbang.](figures/pca_log1p_kmeans_k3.png){width=80%}

## 7.4 Rekomendasi per Segmen

Rekomendasi operasional disusun per segmen. Rekomendasi ini bersifat hipotesis yang perlu
diuji, bukan kesimpulan kausal.

- **Grosir volume tinggi (145 pelanggan; 52,8% belanja).** Semua kategori tinggi. Rekomendasi:
  kontrak harga, prioritas stok, dan manajer akun. KPI: retensi dan share of wallet.
- **Horeca fresh-heavy (212 pelanggan; 30,6% belanja).** Fresh dominan, grocery rendah.
  Rekomendasi: rantai dingin, pengiriman sering, dan paket fresh. KPI: frekuensi pesan dan
  freshness.
- **Retail grocery & detergen (83 pelanggan; 16,6% belanja).** Grocery/deterjen tinggi, fresh
  rendah. Rekomendasi: promo rumah tangga dan bundling deterjen. KPI: basket size dan repeat
  rate.

Untuk cluster 0, fokusnya adalah mempertahankan pelanggan bernilai tinggi. Program loyalitas
dan negosiasi kontrak tahunan lebih relevan daripada diskon agresif. Untuk cluster 1, layanan
lebih penting daripada harga: jaminan kesegaran, jadwal pengiriman, dan ketersediaan produk
segar. Untuk cluster 2, strategi promosi dan bundling lebih berdampak karena pola belanja
mereka terkonsentrasi pada grocery dan deterjen.

## 7.5 Keterbatasan Insight Bisnis

Pertama, `Channel` adalah proxy, bukan label segmentasi sebenarnya. ARI 0,3456 pada alternatif
robust menunjukkan keselarasan moderat, bukan validasi sempurna. Kedua, data tidak memuat
margin, biaya layanan, atau frekuensi transaksi, sehingga nilai pelanggan hanya didekati dari
total belanja. Ketiga, data tampak statis; tidak ada informasi musiman atau tren. Keempat,
region 3 mendominasi, sehingga perbandingan regional tidak seimbang. Kelima, segmen kecil
seperti enam pelanggan ekstrem sangat sensitif terhadap satu atau dua observasi.

Oleh karena itu, rekomendasi sebaiknya dijalankan sebagai pilot dengan kelompok kontrol.
Misalnya, tawarkan layanan prioritas kepada sebagian cluster 0 dan bandingkan retensi serta
share of wallet setelah satu atau dua kuartal. Tanpa uji lapangan, klaim bahwa segmentasi
"meningkatkan profit" belum dapat dibuktikan.

## 7.6 Keputusan Praktis

Untuk keperluan akademik, solusi final tetap Agglomerative $k=2$ karena mengikuti aturan
silhouette yang ditetapkan di awal. Untuk keperluan bisnis, alternatif K-Means `log1p` $k=3$
lebih direkomendasikan karena seimbang, interpretable, dan lebih selaras dengan `Channel`.
Perbedaan ini bukan kontradiksi, melainkan bukti bahwa pemilihan model harus mempertimbangkan
tujuan: deteksi outlier membutuhkan satu pendekatan, segmentasi pasar membutuhkan pendekatan
lain.

# 8. Kesimpulan, Keterbatasan, dan Saran

## 8.1 Kesimpulan

1. **Preprocessing menentukan hasil.** Data `raw` menghasilkan silhouette jauh lebih tinggi
   (0,7031 vs 0,2744), tetapi terutama karena pemisahan outlier. `log1p` menurunkan silhouette
   namun menghasilkan cluster yang lebih seimbang.
2. **K-Means dan Agglomerative memilih $k=2$, dengan karakter berbeda.** K-Means membagi
   36/404 pelanggan; Agglomerative membagi 434/6. Agglomerative unggul pada silhouette dan
   Davies-Bouldin, K-Means unggul pada Calinski-Harabasz dan ARI terhadap `Channel`.
3. **DBSCAN tidak kompetitif pada data ini.** Hanya `minPts=4`, `eps=0,7936` yang menghasilkan
   dua cluster, dengan 66 noise (15%) dan silhouette 0,1050. Kepadatan data tidak seragam.
4. **Stabilitas K-Means cukup baik.** Silhouette 0,5831 ± 0,0186 dan pairwise ARI rata-rata
   0,8986 pada 10 seed.
5. **Solusi final menurut aturan silhouette bukan segmentasi bisnis yang ideal.** Enam
   pelanggan ekstrem menyumbang 6,9% belanja dan terpisah jauh dari massa utama. Mereka lebih
   tepat diperlakukan sebagai akun kunci atau kandidat verifikasi data.
6. **Alternatif robust lebih actionable.** K-Means `log1p` $k=3$ menghasilkan segmen
   145/212/83 dengan pangsa belanja 52,8%/30,6%/16,6%, silhouette 0,2583, dan ARI 0,3456.
   Segmennya—grosir volume tinggi, Horeca fresh-heavy, dan Retail grocery/detergen—lebih
   berguna untuk pilot strategi.

## 8.2 Keterbatasan

- Tidak ada ground truth; `Channel` hanya proxy.
- Data kecil (440 baris) dan sangat miring; segmen kecil mudah berubah.
- Tidak ada informasi margin, frekuensi, atau waktu.
- Pemilihan model berbasis silhouette memiliki bias terhadap pemisahan outlier.
- DBSCAN sangat sensitif terhadap `eps`; grid yang diuji mungkin belum mencakup nilai optimal.
- Runtime hanya satu kali pengukuran.
- Analisis bersifat eksploratif, bukan kausal.

## 8.3 Saran

1. **Validasi eksternal.** Gabungkan data margin, frekuensi pesan, dan retensi untuk menilai
   nilai segmen, bukan hanya total belanja.
2. **Tangani outlier secara eksplisit.** Bandingkan winsorizing, pemisahan akun kunci, dan
   `log1p`; laporkan dampaknya pada silhouette dan interpretasi.
3. **Gunakan consensus clustering.** Jalankan beberapa seed dan algoritma, lalu ukur
   stabilitas segmen sebelum menetapkan kebijakan.
4. **Uji A/B.** Jalankan pilot per segmen dengan kelompok kontrol dan ukur retensi, basket
   size, serta share of wallet.
5. **Perluas fitur.** Tambahkan kategori produk lain, musim, dan wilayah jika tersedia.
6. **Dokumentasikan aturan.** Pertahankan aturan pemilihan parameter dan versi data agar hasil
   dapat direproduksi.

# 9. Referensi

Cardoso, M. (2013). *Wholesale customers* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5030X

Caliński, T., & Harabasz, J. (1974). A dendrite method for cluster analysis.
*Communications in Statistics*, 3(1), 1–27.

Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on
Pattern Analysis and Machine Intelligence*, 1(2), 224–227.

Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for
discovering clusters in large spatial databases with noise. *Proceedings of the Second
International Conference on Knowledge Discovery and Data Mining*, 226–231.

Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1),
193–218.

Kaufman, L., & Rousseeuw, P. J. (1990). *Finding Groups in Data: An Introduction to Cluster
Analysis*. Wiley.

Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Transactions on Information
Theory*, 28(2), 129–137.

MacQueen, J. (1967). Some methods for classification and analysis of multivariate
observations. *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and
Probability*, 1, 281–297.

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of
cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine
Learning Research*, 12, 2825–2830.

Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *Journal of the
American Statistical Association*, 58(301), 236–244.

# 10. Lampiran

## 10.1 Struktur Repo

```text
clustering/
├── data/raw/wholesale_customers.csv
├── main.ipynb
├── requirements.txt
├── reports/
│   ├── figures/
│   ├── results/
│   ├── laporan.md
│   └── laporan.pdf
├── docs/                 # lokal, gitignored
├── .gitignore
├── pyproject.toml
└── README.md
```

## 10.2 Cara Menjalankan

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Buka `main.ipynb`, lalu **Run All**. Notebook mengunduh data jika belum ada, menjalankan
E0–E8, menulis artefak ke `reports/results/` dan `reports/figures/`, lalu mengekspor PDF jika
`typst` tersedia.

## 10.3 Daftar Artefak

```text
reports/results/
  eda_descriptive.csv
  eda_skewness.csv
  eda_correlation.csv
  eda_channel_region.csv
  eda_channel_counts.csv
  eda_region_counts.csv
  preprocessing_comparison.csv
  preprocessing_selection.json
  kmeans_tuning.csv
  kmeans_selected.json
  agglomerative_tuning.csv
  agglomerative_selected.json
  dbscan_tuning.csv
  dbscan_selected.json
  comparison.csv
  comparison_matched_k.csv
  stability_metrics.csv
  stability_ari_matrix.csv
  cluster_profile_mean.csv
  cluster_profile_median.csv
  cluster_channel_crosstab.csv
  cluster_region_crosstab.csv
  cluster_names.csv
  alternative_kmeans_comparison.csv
  alternative_kmeans_k3_profile.csv
  alternative_kmeans_k4_profile.csv
  robust_log1p_kmeans_selection.csv
  robust_log1p_kmeans_profile_mean.csv
  robust_log1p_kmeans_profile_median.csv
  robust_log1p_kmeans_channel_crosstab.csv
  robust_log1p_kmeans_region_crosstab.csv
  robust_log1p_kmeans_spend_share.csv
  robust_log1p_kmeans_names.csv
  final_solution.json
  summary.json
```

```text
reports/figures/
  eda_histograms.png
  eda_boxplots.png
  eda_correlation.png
  eda_channel_region.png
  preprocessing_silhouette.png
  kmeans_elbow.png
  kmeans_silhouette.png
  agglomerative_dendrogram.png
  agglomerative_silhouette.png
  dbscan_kdistance.png
  dbscan_eps_sweep.png
  comparison_metrics.png
  stability_metrics.png
  stability_ari.png
  pca_clusters.png
  cluster_profile_heatmap.png
  cluster_boxplots.png
  cluster_channel_heatmap.png
  cluster_region_heatmap.png
  pca_log1p_kmeans_k3.png
```

## 10.4 Catatan Teknis

- Kolom `Delicassen` pada CSV UCI dinormalkan menjadi `Delicatessen` saat data dimuat.
- Semua figur disimpan pada 300 dpi.
- `random_state=42` digunakan untuk K-Means, PCA, dan split yang melibatkan randomness.
- `Channel` dan `Region` tidak pernah menjadi fitur clustering; keduanya hanya dipakai untuk
  crosstab dan metrik proxy.
- Notebook menyimpan hasil dalam bentuk CSV/JSON agar angka laporan dapat dilacak.
