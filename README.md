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
  ─────────────────────▶ │  /api/v1/detections          │
                         │  /api/v1/reviews             │
                         │  /api/v1/stats               │
                         │  /ws/detections              │
                         └──────────────┬───────────────┘
                                        │
                    ┌───────────────────┼────────────────────┐
                    ▼                   ▼                    ▼
            ┌───────────────┐   ┌───────────────┐   ┌───────────────┐
            │ Detection     │   │ Services      │   │ SQLAlchemy    │
            │ Service       │──▶│ Stats/Review  │──▶│ SQLite/Postgres│
            └───────┬───────┘   └───────────────┘   └───────────────┘
                    ▼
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
```

Lalu ganti data simulasi di `useWasteSimulation` secara bertahap:

1. `POST /api/v1/detections` untuk setiap frame/upload → isi `currentDetection`.
2. `GET /api/v1/detections?limit=20` untuk tabel recent logs.
3. `GET /api/v1/stats/summary?period=today` untuk counter & komposisi.
4. `GET/POST /api/v1/reviews` untuk menggantikan `reviewService` berbasis
   localStorage di `src/services/reviewService.ts`.
5. `WS /ws/detections` untuk live camera.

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
| `GREENWASTE_ADMIN_API_KEY` | kosong | Isi untuk mewajibkan `X-Admin-Key` pada moderasi ulasan. |
| `GREENWASTE_TIMEZONE` | `Asia/Jakarta` | Batas periode `today`. |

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
│   │   ├── v1/            # detections, stats, reviews, meta
│   │   ├── deps.py        # dependency injection
│   │   ├── health.py
│   │   └── ws.py          # WebSocket live camera
│   ├── core/              # settings, logging, errors, middleware, time
│   ├── db/                # SQLAlchemy models + engine
│   ├── ml/                # ONNX detector/classifier, NMS, letterbox, mock
│   ├── schemas/           # Pydantic request/response
│   ├── services/          # detection, image, stats, review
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
- Untuk GPU, ganti provider ONNX Runtime ke `CUDAExecutionProvider` /
  `TensorrtExecutionProvider` dan pasang paket `onnxruntime-gpu`.
- Naikkan jumlah worker Uvicorn hanya jika RAM mencukupi; setiap worker memuat
  salinan model ke memori.
- Model YOLOv8 dari Ultralytics berlisensi AGPL-3.0. Periksa implikasi lisensi
  sebelum distribusi komersial.
