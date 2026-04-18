# Chandra OCR FastAPI Server

A robust, production-ready REST API wrapper for [Chandra OCR ](https://github.com/datalab-to/chandra), built with FastAPI. This server allows you to extract text, markdown, and structured data from images using Chandra's state-of-the-art layout-aware optical character recognition models.

## Features

- **FastAPI Integration:** Fast, async-ready REST API with automatic Swagger/ReDoc documentation.
- **Multiple Inference Backends:** Choose between local HuggingFace (`hf`) or a networked vLLM (`vllm`) server for execution.
- **Lazy Initialization:** Avoids loading heavy vision-language models into memory until the first request is received.
- **Comprehensive Validation:** Strict size, format, and extension validation for uploaded files.
- **Centralized Configuration:** Managed via `pydantic-settings` with simple overrides through environment variables.
- **Cross-Origin Resource Sharing (CORS):** Pre-configured middleware.

## Requirements

- Python 3.10+
- (Optional but Recommended) NVIDIA GPU with sufficient VRAM (minimum ~10-12GB depending on the backend used).

## Project Structure

```text
.
├── app/
│   ├── main.py              # FastAPI entry point
│   ├── config.py            # Environment configurations
│   ├── logging_config.py    # Standardized logging setup
│   ├── schemas.py           # Pydantic request/response models
│   ├── routers/             # API routes
│   │   ├── ocr.py           # POST /ocr implementation
│   │   └── health.py        # GET /health endpoints
│   └── services/
│       └── ocr_service.py   # Chandra OCR wrapper
├── requirements.txt         # Project dependencies
├── run.py                   # Convenience script to start the server
└── .env.example             # Template for environment variables
```

## Setup & Installation

**1. Clone the repository and create a virtual environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

> **Note:** If you intend to use the local HuggingFace method (no Docker required), you must install the `[hf]` extra for Chandra:
> ```bash
> pip install chandra-ocr[hf]
> ```

## Configuration

Settings are managed via environment variables. You can copy the template file to see the default options:

```bash
cp .env.example .env
```

| Environment Variable | Default | Description |
|----------------------|---------|-------------|
| `OCR_METHOD` | `hf` | OCR backend to use: `hf` (local Hugging Face) or `vllm` (Docker-based vLLM) |
| `HOST` | `0.0.0.0` | Server host address |
| `PORT` | `8000` | Server port |
| `DEBUG` | `False` | Enable auto-reload and debug-level logging |
| `MAX_FILE_SIZE_MB` | `10` | Maximum allowed upload size in megabytes |
| `MAX_OUTPUT_TOKENS` | `12384` | Maximum tokens for Chandra to generate |

## Running the Server

**Option A: Let the API run the model locally (HuggingFace Backend)**
Ensure your `OCR_METHOD` is set to `hf`. The application will download the model weights (~10.6GB) on the first startup or request.

```bash
python run.py
```

**Option B: Separate vLLM server**
If you want to use the `vllm` setup for higher throughput, first launch the Chandra vLLM container, set your `OCR_METHOD=vllm`, and then run the API server.

```bash
# Terminal 1: Start vLLM 
chandra_vllm

# Terminal 2: Start your FastAPI server
python run.py
```

## API Documentation

Once the server is running, interactive API documentation is automatically generated:
- **Swagger UI:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

### Endpoints

#### `GET /health`
Checks if the server is responsive.

**Response**
```json
{
  "status": "ok"
}
```

#### `POST /ocr`
Extract text from a provided image using Chandra OCR.

**Request Form-Data**
- `file`: The image file (`.jpg`, `.jpeg`, `.png`)

*Example curl request:*
```bash
curl -X POST http://localhost:8000/ocr \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/your/image.png"
```

**Success Response (200 OK)**
```json
{
  "success": true,
  "text": "# Extracted Markdown Header\n\nAnd the extracted text..."
}
```

**Error Response (400 Bad Request)**
```json
{
  "success": false,
  "error": "File size (15.0 MB) exceeds the maximum limit of 10 MB."
}
```
