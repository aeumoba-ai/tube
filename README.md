# Ponytail VTuber Rig

Rig VTuber 2D berbasis webcam (kepala, bola mata, kedip, mulut) untuk OBS, siap deploy ke Vercel.

## Jalankan lokal

```bash
npm install
npm run dev
```

Buka `http://localhost:5173`, klik **Aktifkan Kamera**. Duduk tegak menghadap kamera selama ~1 detik pertama saat kalibrasi pose netral; setelah itu rig mengikuti gerak relatif terhadap pose tersebut. Slider dipakai untuk uji manual bila kamera belum aktif.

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
