# Ponytail VTuber Rig

Rig VTuber 2D berbasis webcam (kepala, bola mata, kedip, mulut) untuk OBS, siap deploy ke Vercel.

## Jalankan lokal

```bash
npm install
npm run dev
```

Buka `http://localhost:5173`, klik **Aktifkan Kamera**. Duduk tegak menghadap kamera ~1–2 detik pertama saat kalibrasi pose netral berjalan; setelah itu rig mengikuti gerak relatif terhadap pose tersebut. Slider dipakai untuk uji manual bila kamera belum aktif.

## Pipeline pelacakan
1. **Ekstraksi fitur** — rasio multi-landmark yang invarian terhadap posisi/zoom: pusat rigid (dahi+dagu+telinga), yaw dari offset hidung + asimetri jarak pipi, pitch dari kedudukan hidung terhadap garis mata + proporsi tinggi wajah, roll dari sudut garis mata & telinga, gaze dari iris, plus *eye aspect ratio* dan geometri bibir sebagai cadangan kedip/mulut.
2. **Median-of-3** — membuang spike satu-frame dari landmark.
3. **Kalibrasi netral** — 30+ frame dengan gerbang stabilitas (diperpanjang bila Anda masih bergerak) dan trimmed mean berbasis MAD sehingga kedip/gerakan awal tidak merusak kalibrasi; neutral pelan menyerap drift (pencahayaan/postur) lewat filter 30 s yang hanya aktif saat wajah nyaris diam.
4. **Pemetaan** — soft-saturation `tanh` (tanpa snap di ujung rentang), deadband mikro, recalibrasi cepat bila wajah pindah jauh (>0.35 unit).
5. **Penyaringan One-Euro** per kanal — rata-rata berat saat diam (stabil penuh), cutoff naik saat bergerak cepat (tanpa lag); kedip memakai follow asimetris cepat-tutup/lambat-buka.
6. **Wajah hilang** — target meluncur mulus kembali ke pose netral; kedip idle jalan terus; status menampilkan kualitas pelacakan.

## Deploy ke Vercel

```bash
npm i -g vercel
vercel
```

Atau import repo ini di dashboard Vercel (framework Vite, build `npm run build`, output `dist`). Semua aset — termasuk WASM dan model MediaPipe — di-host sendiri, tanpa CDN eksternal. Kamera butuh HTTPS (Vercel otomatis menyediakannya).

## OBS Browser Source

Tambahkan **Browser** dengan URL:

```
https://<domain-vercel>.vercel.app/?obs=1
```

- Centang *Shutdown source when not visible* jika ingin kamera berhenti saat scene tidak aktif.
- Background transparan otomatis pada `?obs=1`, tanpa panel kontrol.
- Tambahkan `&mirror=0` jika arah gerak terasa terbalik.
- Jika OBS meminta izin kamera, izinkan sekali (atau jalankan OBS dengan opsi izin otomatis).
- Ukuran disarankan 1920x1080; rig otomatis menyesuaikan tinggi layar.
