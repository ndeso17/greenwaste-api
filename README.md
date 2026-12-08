# GreenWaste API

Backend untuk dashboard **GreenWaste** (`greenwaste-v2`, branch `feat/ui-pkk`).
Layanan ini menjalankan **object detection + classification** dari dua model ONNX,
lalu mengekspos API bisnis untuk riwayat deteksi, statistik, ulasan warga, dan
streaming kamera live.

## Kenapa Python + FastAPI + ONNX Runtime?

| Kebutuhan | Alasan pilihan |
| --- | --- |
| Inference model | Ekosistem Python adalah rumah utama YOLO/ResNet/ONNX. `onnxruntime` ringan, cepat di CPU, dan tidak memaksa instalasi PyTorch penuh saat produksi. |
| API bisnis | FastAPI memberi validasi Pydantic v2, OpenAPI otomatis, async I/O, dependency injection, dan WebSocket native. |
| Performa | Inference dijalankan di threadpool agar event loop tetap responsif. ONNX Runtime memakai semua core CPU yang tersedia. |
| Portabilitas | Model ONNX yang sama bisa jalan di laptop demo, VPS, Raspberry Pi, atau diganti provider GPU tanpa mengubah kode API. |
| Maintainability | Pemisahan jelas: `api/` (HTTP), `services/` (bisnis), `ml/` (inference), `db/` (persistence). Adapter pattern membuat model bisa diganti tanpa menyentuh route. |

Alternatif yang dipertimbangkan: Django REST (terlalu berat untuk serving model
real-time), NestJS (inference Node.js lebih terbatas), dan Go (butuh sidecar
Python untuk inference). Untuk kombinasi inference + API bisnis, FastAPI adalah
titik seimbang terbaik.

## Arsitektur

```text
                         ┌──────────────────────────────┐
  Next.js (feat/ui-pkk)  │  FastAPI                     │
  ─────────────────────▶ │  /api/v1/system              │
                         │  /api/v1/detections          │
                         │  /api/v1/reviews             │
                         │  /api/v1/stats               │
                         │  /ws/detections              │
                         └──────────────┬───────────────┘
                                        │
                    ┌───────────────────┼────────────────────┐
                    ▼                   ▼                    ▼
            ┌───────────────┐   ┌───────────────┐   ┌───────────────┐
            │ SystemService │   │ Detection     │   │ SQLAlchemy    │
            │ bins/actuator │   │ Service       │──▶│ SQLite/Postgres│
            │ AUTO loop     │   └───────┬───────┘   └───────────────┘
            └───────┬───────┘           │
                    ▼                   ▼
            ┌──────────────────────────────────────┐
            │ InferencePipeline                    │
            │  1. YOLOv8-seg ONNX (best.onnx)      │
            │  2. crop bbox → ResNet18 ONNX        │
            │  3. class mapping → 6 kategori UI    │
            └──────────────────────────────────────┘
```

## Kontrak model

Letak default: `../model` (di luar repo, agar file besar tidak masuk git).

### `best.onnx` — detector

- Task: **YOLOv8n-seg** (deteksi + segmen).
- Input: `images`, `float32[1, 3, 640, 640]`, RGB, normalisasi 0..1, letterbox 114.
- Output:
  - `output0`: `float32[1, 43, 8400]` = 4 box + 7 class score + 32 mask coefficient.
  - `output1`: `float32[1, 32, 160, 160]` = mask prototypes.
- Class dari metadata ONNX:
  `{0: green, 1: kaca, 2: kardus, 3: kertas, 4: logam, 5: organik, 6: plastik}`.

### `resnet18_model.onnx` — classifier

- Input: `input`, `float32[batch, 3, 224, 224]`.
- Output: `logits`, `float32[batch, 7]`.
- Preprocessing: resize crop 224×224 + normalisasi ImageNet.
- Tidak ada label di metadata, sehingga urutan 7 kelas mengikuti
  `classifier_classes` di `config/classes.json`. **Jika model dilatih dengan
  urutan berbeda, ubah daftar tersebut** (terpisah dari mapping detektor).

### Mapping kategori

`green` dipetakan ke **Organik** karena dashboard hanya punya 6 bin. Mapping
lengkap ada di `config/classes.json` dan dapat diubah tanpa menyentuh kode.
Response tetap menyertakan `raw_class` (nama kelas model) di samping `category`
(kategori UI).

Pipeline klasifikasi:

1. Detector menemukan objek + bbox + confidence.
2. Setiap crop dijalankan ke classifier.
3. Jika confidence classifier ≥ `GREENWASTE_CLASSIFIER_CONFIDENCE_THRESHOLD`
   (default 0.40) **dan** tidak lebih rendah dari confidence detector, hasil
   classifier menjadi kelas final; jika tidak, hasil detector yang dipakai.
   Kedua prediksi tetap dikembalikan.

## Quickstart (laptop demo)

Prasyarat: Python 3.11+ dan model ONNX di `../model`.

```bash
cd greenwaste-api

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env
# sesuaikan GREENWASTE_MODEL_DIR bila model tidak berada di ../model

uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Buka:

- Swagger UI: <http://localhost:8000/docs>
- ReDoc: <http://localhost:8000/redoc>
- Health: <http://localhost:8000/health/ready>
- Metadata model: <http://localhost:8000/api/v1/meta>

Jika model belum tersedia atau gagal dimuat, backend otomatis memakai **mock
engine** (kecuali `GREENWASTE_INFERENCE_BACKEND=onnx`). Mock engine berguna saat
mengerjakan frontend tanpa menunggu model.

### Docker (opsional)

Model tidak ikut ke image; mount folder model saat menjalankan container:

```bash
docker build -t greenwaste-api .
docker run --rm -p 8000:8000 \
  -v /absolute/path/to/model:/models:ro \
  -e GREENWASTE_MODEL_DIR=/models \
  greenwaste-api
```

## Endpoint

| Method | Path | Keterangan |
| --- | --- | --- |
| GET | `/health/live` | Liveness probe. |
| GET | `/health/ready` | Cek DB + model siap. |
| GET | `/api/v1/meta` | Info model, daftar kelas, kategori, warna, sudut servo. |
| GET | `/api/v1/system` | Snapshot mesin: mode, sumber kamera, tong, aktuator, telemetri, deteksi aktif. |
| POST | `/api/v1/system/mode` | Set `AUTO` / `MANUAL`. |
| POST | `/api/v1/system/mode/toggle` | Toggle mode. |
| POST | `/api/v1/system/emergency-stop` | Hentikan mesin darurat. |
| POST | `/api/v1/system/emergency-reset` | Nyalakan kembali mesin. |
| POST | `/api/v1/system/pause` | Jeda/lanjutkan simulasi. |
| POST | `/api/v1/system/pause/toggle` | Toggle jeda. |
| POST | `/api/v1/system/conveyor-speed` | Atur kecepatan konveyor (0–50 cm/s). |
| POST | `/api/v1/system/camera-source` | Pilih sumber kamera: `simulation` / `webcam` / `ipcam`. |
| POST | `/api/v1/system/ip-camera` | Atur URL + token kamera IP (admin). Token tidak dikembalikan. |
| GET | `/api/v1/system/ip-camera/frame` | Frame JPEG terakhir dari kamera IP (`404` bila belum ada). |
| POST | `/api/v1/system/arm-angle/{category}` | Atur sudut armbot kategori (-75..75). |
| POST | `/api/v1/system/arm-angle/{category}/reset` | Kembalikan sudut armbot ke bawaan. |
| POST | `/api/v1/system/bins/{category}/empty` | Kosongkan satu tong. |
| POST | `/api/v1/system/manual` | Kirim satu item ke tong tertentu. |
| POST | `/api/v1/auth/admin-pin` | Verifikasi PIN admin di server. |
| POST | `/api/v1/detections` | Upload gambar (multipart) → deteksi + klasifikasi. |
| POST | `/api/v1/detections/base64` | Sama, input base64/data URL. |
| GET | `/api/v1/detections` | Riwayat run (filter kategori, `since`, `until`). |
| GET | `/api/v1/detections/{id}` | Detail satu run. |
| DELETE | `/api/v1/detections/{id}` | Hapus run. |
| GET | `/api/v1/stats/summary` | Total objek, per kategori, confidence, throughput. |
| GET | `/api/v1/stats/timeseries` | Agregasi per jam/hari. |
| GET | `/api/v1/reviews` | Daftar ulasan warga. |
| POST | `/api/v1/reviews` | Kirim ulasan. |
| POST | `/api/v1/reviews/{id}/reply` | Balas ulasan (butuh `X-Admin-Key` bila dikonfigurasi). |
| DELETE | `/api/v1/reviews/{id}` | Hapus ulasan (butuh `X-Admin-Key` bila dikonfigurasi). |
| WS | `/ws/detections` | Kirim frame biner, terima JSON deteksi. |

### Contoh upload

```bash
curl -X POST http://localhost:8000/api/v1/detections \
  -F "file=@sampah.jpg" \
  -F "save=true"
```

Response (dipotong):

```json
{
  "id": "0f0f...",
  "created_at": "2026-12-08T03:15:22.123Z",
  "source": "upload",
  "image": { "filename": "sampah.jpg", "width": 1280, "height": 720 },
  "detections": [
    {
      "id": "8a2c...",
      "category": "Plastik",
      "raw_class": "plastik",
      "english_name": "Plastic",
      "confidence": 96.42,
      "bbox": { "x": 38.1, "y": 34.8, "width": 24.3, "height": 31.7 },
      "detector": { "name": "plastik", "confidence": 94.1 },
      "classifier": { "name": "plastik", "confidence": 96.42 }
    }
  ],
  "model": {
    "backend": "onnx",
    "detector": "best.onnx",
    "classifier": "resnet18_model.onnx",
    "detector_input_size": 640,
    "classifier_input_size": 224
  },
  "latency_ms": 128.4
}
```

Catatan kompatibilitas frontend: `category`, `confidence` (0–100), dan `bbox`
(persentase 0–100) sudah cocok dengan tipe `DetectionEvent` di
`greenwaste-v2/src/types/index.ts`. Backend memakai snake_case; mapping tipis di
frontend:

```ts
import type { DetectionEvent } from '@/types';

function toDetectionEvent(dto: any, run: any): DetectionEvent {
  return {
    id: dto.id ?? run.id,
    category: dto.category,
    englishName: dto.english_name,
    confidence: dto.confidence,
    timestamp: new Date(run.created_at).toLocaleTimeString('id-ID'),
    bbox: dto.bbox,
    itemName: dto.item_name || dto.english_name,
  };
}
```

### Contoh WebSocket

```js
const ws = new WebSocket("ws://localhost:8000/ws/detections?save=false");

ws.onmessage = (event) => {
  const message = JSON.parse(event.data);
  if (message.type === "detection") {
    const best = message.data.detections[0];
    console.log(best.category, best.confidence, best.bbox);
  }
};

// Kirim frame dari canvas / kamera sebagai Blob biner:
ws.send(blob);
```

Protokol: server mengirim `{"type":"ready",...}` saat connect. Client mengirim
frame biner; server membalas `{"type":"detection","data":...}`. Kirim teks
`ping` untuk mendapat `{"type":"pong"}`.

## Integrasi frontend `feat/ui-pkk`

Tambahkan ke `.env.local` Next.js:

```bash
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
# Opsional; hanya wajib bila GREENWASTE_ADMIN_API_KEY diisi.
NEXT_PUBLIC_ADMIN_API_KEY=
```

Frontend sekarang adalah thin client. Semua state mesin dan aturan bisnis berada
di backend:

1. `useWasteSystem` polling `GET /api/v1/system` setiap 1,5 detik untuk tong,
   aktuator, telemetri, dan deteksi aktif.
2. Tombol admin (mode, emergency stop, kecepatan, kosongkan tong, pilih tong
   manual) memanggil endpoint `/api/v1/system/*`; backend mengembalikan snapshot
   terbaru sehingga UI tidak menghitung state sendiri.
3. Mode `AUTO` menjalankan loop penyortiran di backend. Setiap event menaikkan
   isi tong, menggerakkan servo, dan memperbarui telemetri.
4. Upload `POST /api/v1/detections` dan frame kamera lewat
   `WS /ws/detections?save=true` ikut memperbarui state mesin yang sama.
5. `reviewService` memakai `GET/POST /api/v1/reviews`; balas/hapus memakai
   `X-Admin-Key`. PIN admin diverifikasi oleh `POST /api/v1/auth/admin-pin`.

CORS sudah mengizinkan `http://localhost:3000` dan `http://127.0.0.1:3000`
(default; ubah lewat `GREENWASTE_CORS_ORIGINS`).

## Konfigurasi

Semua setting memakai prefix `GREENWASTE_` dan bisa ditaruh di `.env`.
Contoh lengkap ada di `.env.example`.

| Variable | Default | Keterangan |
| --- | --- | --- |
| `GREENWASTE_MODEL_DIR` | `../model` | Folder berisi file ONNX. |
| `GREENWASTE_INFERENCE_BACKEND` | `auto` | `auto` / `onnx` / `mock`. |
| `GREENWASTE_DETECTOR_ENABLED` | `true` | Matikan untuk mode klasifikasi saja. |
| `GREENWASTE_CLASSIFIER_ENABLED` | `true` | Matikan untuk mode detector saja. |
| `GREENWASTE_DETECTOR_CONFIDENCE_THRESHOLD` | `0.25` | Ambang deteksi. |
| `GREENWASTE_DETECTOR_IOU_THRESHOLD` | `0.45` | Ambang NMS. |
| `GREENWASTE_CLASSIFIER_CONFIDENCE_THRESHOLD` | `0.40` | Ambang override classifier. |
| `GREENWASTE_DATABASE_URL` | SQLite `data/greenwaste.db` | Bisa diganti PostgreSQL. |
| `GREENWASTE_CORS_ORIGINS` | localhost:3000 | Pisahkan dengan koma atau JSON array. |
| `GREENWASTE_MAX_UPLOAD_MB` | `10` | Batas ukuran upload/frame. |
| `GREENWASTE_ADMIN_API_KEY` | kosong | Isi untuk mewajibkan `X-Admin-Key` pada moderasi ulasan dan kontrol mesin. |
| `GREENWASTE_ADMIN_PIN` | `123456` | PIN login panel admin (diverifikasi server). |
| `GREENWASTE_IP_CAMERA_URL` | kosong | URL stream MJPEG/snapshot JPEG, mis. `http://192.168.1.10:8080/video`. Bisa diubah dari halaman Setting. |
| `GREENWASTE_IP_CAMERA_API_KEY` | kosong | Token kamera; dikirim backend sebagai header, tidak pernah ke browser. |
| `GREENWASTE_IP_CAMERA_API_KEY_HEADER` | `X-Api-Key` | Nama header token kamera. |
| `GREENWASTE_IP_CAMERA_POLL_SECONDS` | `1.5` | Jarak minimum antar frame yang diproses (0.2–60 detik). |
| `GREENWASTE_IP_CAMERA_TIMEOUT_SECONDS` | `10` | Timeout koneksi/baca awal kamera. |
| `GREENWASTE_IP_CAMERA_RETRY_SECONDS` | `5` | Jeda sebelum mencoba ulang setelah stream gagal. |
| `GREENWASTE_SIMULATION_ENABLED` | `true` | Jalankan loop AUTO di backend. Matikan bila mesin nyata menggantikan simulator. |
| `GREENWASTE_SYSTEM_SEED_DEMO_STATE` | `true` | Isi tong awal dengan data demo. |
| `GREENWASTE_SEED_DEMO_REVIEWS` | `true` | Isi 3 ulasan demo saat database masih kosong. |
| `GREENWASTE_TIMEZONE` | `Asia/Jakarta` | Batas periode `today`. |
| `GREENWASTE_MAX_RAM_MB` | `0` | Hard cap RAM proses via `RLIMIT_AS`. `0` = tanpa batas. |
| `GREENWASTE_MAX_CPU_PERCENT` | `0` | Budget CPU (% satu core). `100` = 1 core. `0` = tanpa batas. |
| `GREENWASTE_CPU_AFFINITY` | kosong | Pin ke core tertentu, mis. `0,1`. |
| `GREENWASTE_MAX_CONCURRENCY` | `0` | Maksimal request HTTP berjalan; sisanya menunggu. |
| `GREENWASTE_THREAD_POOL_WORKERS` | `0` | Ukuran thread pool untuk inference/upload. |
| `GREENWASTE_ONNX_INTRA_OP_THREADS` | `2` | Thread paralel di dalam satu operasi ONNX. |
| `GREENWASTE_ONNX_INTER_OP_THREADS` | `1` | Thread paralel antar operasi ONNX. |
| `GREENWASTE_ONNX_CPU_MEM_ARENA` | `true` | `false` = arena CPU dilepas tiap run (RAM lebih kecil, sedikit lebih lambat). |

### Membatasi RAM & CPU

Semua limit bersifat opt-in: biarkan `0`/kosong untuk memakai default OS.
Contoh untuk edge box kecil:

```bash
# .env
GREENWASTE_ONNX_INTRA_OP_THREADS=1
GREENWASTE_ONNX_INTER_OP_THREADS=1
GREENWASTE_ONNX_CPU_MEM_ARENA=false
GREENWASTE_THREAD_POOL_WORKERS=2
GREENWASTE_MAX_CONCURRENCY=4
GREENWASTE_MAX_RAM_MB=1024
GREENWASTE_MAX_CPU_PERCENT=50
# GREENWASTE_CPU_AFFINITY=0,1   # opsional, override core pinning
```

Cara kerja:

1. **RAM** — `GREENWASTE_MAX_RAM_MB` dipasang sebagai `RLIMIT_AS` saat startup.
   Setel di atas pemakaian steady-state (model + Python), mis. `1024`–`1536`.
   Terlalu kecil membuat alokasi gagal (`MemoryError`) atau proses dibunuh
   kernel. Kombinasikan dengan `GREENWASTE_ONNX_CPU_MEM_ARENA=false` agar
   virtual memory ONNX tidak membengkak.
2. **CPU** — `GREENWASTE_MAX_CPU_PERCENT` dicoba sebagai kuota cgroup v2
   (`cpu.max`). Bila proses tidak memiliki cgroup yang bisa ditulis (umum pada
   sesi desktop), backend otomatis fallback ke pinning `ceil(percent/100)` core
   dan mencatatnya di log. Untuk throttling sub-core yang presisi gunakan
   systemd `CPUQuota=` atau `docker run --cpus=0.5`.
3. **Beban** — `GREENWASTE_THREAD_POOL_WORKERS` membatasi thread inference,
   sedangkan `GREENWASTE_MAX_CONCURRENCY` memberi backpressure pada request HTTP.
4. **ONNX** — `GREENWASTE_ONNX_INTRA_OP_THREADS` / `INTER_OP_THREADS` adalah
   kontrol CPU paling langsung untuk inference. Nilai `1/1` paling aman untuk
   mesin 1–2 core. Backend juga mengekspor `OMP_NUM_THREADS`,
   `OPENBLAS_NUM_THREADS`, dan `MKL_NUM_THREADS` agar library native ikut patuh.

Log startup menampilkan ringkasan, contoh:

```text
Resource limits active: ram<=1024MB, cpu<=50%, threads=2
```

Jalankan satu worker uvicorn (`--workers 1`) agar batas ini mencakup seluruh
proses; bila butuh multi-worker, batasi per container/cgroup, bukan per proses.

## Testing

```bash
source .venv/bin/activate
pytest
ruff check app tests scripts
```

Test suite memakai mock engine + SQLite sementara, jadi tidak membutuhkan model
ONNX. Untuk menguji model asli secara manual:

```bash
python scripts/infer_image.py /path/to/foto.jpg --pretty
python scripts/infer_image.py /path/to/foto.jpg --masks --pretty
```

Script akan menampilkan backend yang dipakai, deteksi, bbox, confidence, dan
prediksi classifier.

## Struktur project

```text
greenwaste-api/
├── app/
│   ├── api/
│   │   ├── v1/            # system, detections, stats, reviews, meta, auth
│   │   ├── deps.py        # dependency injection
│   │   ├── health.py
│   │   └── ws.py          # WebSocket live camera
│   ├── core/              # settings, logging, errors, middleware, time
│   ├── db/                # SQLAlchemy models + engine + demo seed
│   ├── ml/                # ONNX detector/classifier, NMS, letterbox, mock
│   ├── schemas/           # Pydantic request/response
│   ├── services/          # system state, detection, image, stats, review
│   ├── domain.py          # 6 kategori + metadata warna/servo
│   └── main.py            # app factory + lifespan
├── config/classes.json    # kontrak kelas model → kategori UI
├── models/README.md       # dokumentasi artefak model
├── scripts/infer_image.py
├── tests/
├── .env.example
├── Dockerfile
├── Makefile
└── pyproject.toml
```

## Catatan produksi

- Ganti SQLite dengan PostgreSQL:
  `pip install -e ".[postgres]"` lalu set
  `GREENWASTE_DATABASE_URL=postgresql+asyncpg://user:pass@host/db`.
- Jalankan di belakang reverse proxy (Nginx/Caddy) dan batasi ukuran body.
- Isi `GREENWASTE_ADMIN_API_KEY` sebelum deploy publik; endpoint inference saat
  ini terbuka dan perlu auth/rate limit bila diekspos ke internet.
- Schema DB saat ini dibuat dengan `create_all` untuk demo. Tambahkan Alembic
  sebelum mengelola migrasi produksi.
- State mesin (`SystemService`) disimpan di memori proses. Jalankan satu worker
  atau pindahkan state ke Redis/DB bila backend di-scale horizontal.
- Untuk GPU, ganti provider ONNX Runtime ke `CUDAExecutionProvider` /
  `TensorrtExecutionProvider` dan pasang paket `onnxruntime-gpu`.
- Naikkan jumlah worker Uvicorn hanya jika RAM mencukupi; setiap worker memuat
  salinan model ke memori.
- Model YOLOv8 dari Ultralytics berlisensi AGPL-3.0. Periksa implikasi lisensi
  sebelum distribusi komersial.
