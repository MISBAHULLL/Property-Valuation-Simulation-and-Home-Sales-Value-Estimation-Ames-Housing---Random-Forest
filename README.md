#  Simulasi Valuasi Harga Properti & Estimasi Nilai Jual Rumah

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange?logo=scikit-learn)
![SHAP](https://img.shields.io/badge/Explainable%20AI-SHAP-green)
![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)

Proyek ini bertujuan untuk membangun simulasi valuasi harga properti dan mengestimasi nilai jual rumah secara presisi menggunakan teknik Machine Learning. Model regresi dibangun dalam sebuah *end-to-end pipeline* yang komprehensif, memanfaatkan dataset **Ames Housing**. Selain memprediksi harga prope, kami juga menggunakan Explainable AI (SHAP) untuk memahami arah dan dampak berbagai fitur terhadap harga jual rumah.

---

##  Daftar Isi
1. [Latar Belakang Proyek](#-latar-belakang-proyek)
2. [Alur Kerja (Machine Learning Pipeline)](#-alur-kerja-machine-learning-pipeline)
3. [Eksplorasi Data (EDA)](#-eksplorasi-data-eda)
4. [Pemodelan Model & Evaluasi](#-pemodelan-model--evaluasi)
5. [Explainable AI (Interpretasi Model)](#-explainable-ai-interpretasi-model)
6. [Persyaratan & Instalasi](#-persyaratan--instalasi)

---

##  Latar Belakang Proyek
Pasar properti memiliki kompleksitas yang tinggi karena dipengaruhi oleh puluhan fitur mulai dari spesifikasi bangunan, kualitas, lokasi, hingga kondisi lingkungan. Proyek ini memecahkan masalah penilaian rumah manual dengan pendekatan algoritmik berbasis **Random Forest Regressor**, di mana hasil prediksi kemudian dibedah secara mendalam menggunakan SHAP (Explainable AI) agar dapat diinterpretasi oleh *stakeholder* pendukung keputusan.

##  Alur Kerja (Machine Learning Pipeline)
Proyek ini diorkestrasi melalui tahapan ML Pipeline berikut:
1. **Data Acquisition**: Mengintegrasikan dataset Ames Housing berskala besar.
2. **EDA & Visualisasi**: Menganalisis distribusi target harga jual `(SalePrice)` serta distribusinya setelah transformasi Logaritma untuk mencapai normalitas distribusi (Log1p Transform).
3. **Handling Missing Values & Encoding**: Melakukan imputasi secara sistematis (menggunakan metode yang disesuaikan dengan jenis fitur) dan *One-Hot Encoding* untuk variabel kategorikal.
4. **Outlier Detection**: Melokalisasi dan mengatasi data ekstrem yang berpotensi merusak presisi model akibat *noise*.
5. **Modeling**: Membangun algoritma `RandomForestRegressor`.
6. **Model Assessment**: Evaluasi performa komprehensif menggunakan metrik standard seperti MAE, RMSE, dan $R^2$.
7. **Explainable AI**: Mengulik *Feature Importance* dan plotting *SHAP values*.
8. **Simulasi What-If**: Menyediakan kapabilitas simulasi eksperimental yang memungkinkan observasi perubahan harga berdasarkan input skenario (misal: "Bagaimana jika material diganti menjadi kualitas yang lebih tinggi?").

---

##  Eksplorasi Data (EDA)

Pemahaman kondisi dataset dilakukan dengan pengecekan kelengkapan data *(Missing Values)* dan pengamatan terhadap kualitas bangunan (*Overall Quality*).

### Persentase Missing Value
![Persentase Missing Value](Persentase%20Missing%20value.png)

### Kualitas Keseluruhan Bangunan
![Overall Quality](OveralQuall.png)

---

##  Pemodelan Model & Evaluasi

Proyek ini telah mengekspor model regresi pada file `ames_rf_model.pkl` yang siap didistribusikan ke *production environment* untuk mengestimasi variabel yang dinamis. 

### Analisis Error Model
Evaluasi performa ditinjau lewat analisis penyebaran residual error antara nilai Aktual dan hasil Prediksi dari Model Pembelajaran Mesin:

![Analisis Error](Analisis%20Error.png)

*(Sebaran residual error menunjukan distribusi prediksi sebagian besar memiliki korelasi yang sangat baik, mempertahankan prediksi di nilai yang relevan sesuai mayoritas harga perumahan).*

---

##  Explainable AI (Interpretasi Model)

Pada ranah industri terapan dan pendukung tata niaga, menjawab *Why* (Mengapa model memprediksi harga tersebut) lebih krusial dibandingkan metrik presisi $R^2$ saja. Untuk memecahkan kebutuhan *black-box* di Machine Learning, kami menerapkan simulasi TreeSHAP dan *Feature Importances*.

### Top Fitur Penentu Harga
![Top Fitur](Top-Fitur.png)

### Arah & Dampak Fitur terhadap Nilai Rumah (SHAP)
![Arah Dampak Fitur Terhadap Rumah](Arah-Dampak-Fitur-Terhadap-Rumah.png)

**Kesimpulan Utama EAI:**
1. **OverallQual (Kualitas Keseluruhan):** Merupakan metrik dominan dan paling berdampak yang sanggup melambungkan estimasi valuasi ekuitas secara tajam saat skor kelayakannya tinggi.
2. **GrLivArea (Luas Area Hidup):** Fitur vital pos ke-2; semakin besar ukuran luasan atas-tanah suatu bangunan, semakin kuat pula peningkatkan nilai propertinya.
3. **Tahun Dibangun & Kapasitas Kendaraan/Garasi:** Menegaskan bahwa rumah-rumah modern (dibangun di tahun mendekati masa kini) dengan ruang tampung garasi memadai, sangat dihargai dan menjadi *deal-breaker* di pasar properti.

---

##  Persyaratan & Instalasi

Untuk mencoba simulasi *What-If* dan menjalankan instrumen analitik ini secara langsung pada mesin lokal:

1. Klon repositori berikut ke direktori pengembangan Anda:
   ```bash
   git clone <url-repo-anda>
   cd <nama-folder-repo>
   ```

2. Pastikan paket dependensi berikut telah dipersiapkan *(Library standar Data Science & Machine Learning)*:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn shap joblib
   ```

3. Jalankan file Jupyter Notebook melalui Command Prompt/Terminal:
   ```bash
   jupyter notebook Estimated-Home-Value.ipynb
   ```

##  Struktur Konfigurasi Repositori
-  `Estimated-Home-Value.ipynb`: *Script Eksperimen & Pipeline Machine Learning Utuh*
-  `ames_rf_model.pkl`: *Model Prediksi Final (Dumped Random Forest Regressor)*
-  `*.png`: *Visual Data Historis & Temuan Grafik Insight Pendukung (EAI)*
-  `README.md`: *Berkas Petunjuk Penggunaan (Anda sedang membaca direktori ini)*

---
*Proyek simulasi perumahan (*Ames Housing Dataset*) disusun terstruktur untuk membuktikan kapabilitas pipeline evaluasi harga dengan metodologi Data Science praktis dan berdaya guna tinggi.*
