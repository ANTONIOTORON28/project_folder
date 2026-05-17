# ⚓ Sistem Rekomendasi Kapal Phinisi — Labuan Bajo

Sistem rekomendasi paket wisata kapal phinisi menggunakan **Sentence-BERT** dan **Content-Based Filtering**.

## 🚀 Deploy ke Streamlit Cloud

### File yang wajib ada di GitHub:
```
📁 repo/
├── app.py                    ← aplikasi utama
├── labuan_bajo_boats.csv     ← dataset kapal
├── requirements.txt          ← dependensi Python
└── .gitignore
```

> **Catatan:** Folder `output_bajo/images/` (gambar lokal) tidak perlu di-upload ke GitHub.  
> Di Streamlit Cloud, gambar otomatis diambil dari kolom `image_url` di CSV.

---

### Langkah Deploy:

1. **Push ke GitHub** — pastikan semua file di atas ada
2. Buka [share.streamlit.io](https://share.streamlit.io)
3. Klik **New app**
4. Pilih repo → branch `main` → main file: `app.py`
5. Klik **Deploy**

---

## 💻 Jalankan Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

Jika punya folder `output_bajo/images/` (foto kapal lokal), taruh di samping `app.py`.  
App akan otomatis pakai file lokal jika ada, URL jika tidak ada.

---

## 📊 Kolom CSV yang Dibutuhkan

| Kolom | Keterangan |
|---|---|
| `nama_kapal` | Nama kapal phinisi |
| `kategori` | LUXURY / VIP / VVIP / dll |
| `harga` | Harga paket (string) |
| `harga_numeric` | Harga dalam angka |
| `durasi` | Durasi trip (misal: 3D2N) |
| `kapasitas` | Kapasitas penumpang |
| `destinasi` | Destinasi yang dikunjungi |
| `fasilitas` | Fasilitas kapal (comma-separated) |
| `layanan` | Layanan tersedia (comma-separated) |
| `deskripsi` | Deskripsi lengkap paket |
| `image_url` | URL foto kapal (untuk Cloud) |
| `image_local` | Path file lokal (untuk PC) |
| `link` | URL halaman asli kapal |
| `content` | Gabungan teks untuk SBERT |
