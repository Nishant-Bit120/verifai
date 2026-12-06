# VerifAI: Multimodal AI Image & Text Detector

VerifAI is an explainable multimodal AI detection system that determines whether digital text, photos, and PDF documents are authentic (human/camera) or synthetic (AI-generated).

---

## Architecture & Detection Pipeline

```
Text Upload / Paste -> Preprocessing & Tokenization -> TF-IDF (Word + Char) -> Logistic Regression -> Backend API -> Frontend
Image Upload / PDF -> Normalization & Resize -> CNN Feature Extraction (ResNet-18) -> Softmax Score -> Backend API -> Frontend
```

- **Frontend Client (`index.html`)**:
  - Standalone in-browser forensics: EXIF/metadata header inspection, high-frequency sensor noise delta, bilateral symmetry analysis, sentence burstiness (CV), stock LLM transition phrase density, and in-browser neural language modeling via `@xenova/transformers` (DistilGPT-2).
  - Interactive visual spectrum gauge, real-time confidence needle, and explainable signal badges.
  - Automatic connection to local or cloud FastAPI backend with graceful fallback to browser forensics.
- **Backend Service (`app.py`)**:
  - FastAPI server serving both API endpoints and the frontend SPA directly on port `7860`.
  - Scikit-learn TF-IDF + Logistic Regression for text classification (`text_model.joblib`).
  - PyTorch ResNet-18 transfer learning for synthetic image detection (`image_model.pt`).
  - Complete input validation and clear health diagnostics (`/api/health`).

---

## 1. Quick Start: Run Locally

### Option A: One-Click Runner (Windows)
Double-click `run_backend.bat`. It will launch the Uvicorn server on `http://127.0.0.1:7860/` and automatically open your default browser.

### Option B: Command Line (PowerShell / Terminal)
```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Run the backend (serves both API and frontend UI)
uvicorn app:app --host 127.0.0.1 --port 7860 --reload
```

Open [http://127.0.0.1:7860/](http://127.0.0.1:7860/) in your browser.

---

## 2. Training the Machine Learning Models

### A. Text Model Training (`train_text.py`)
Trained using a Scikit-learn pipeline featuring word-level TF-IDF n-grams + character-level boundary n-grams and regularized Logistic Regression.

- **Fast Verification (Built-in Demo Dataset)**:
  ```powershell
  python train_text.py --demo
  ```
- **Production Training (Full Kaggle Dataset)**:
  1. Download the [ai-vs-human-text dataset](https://www.kaggle.com/datasets/shanegerami/ai-vs-human-text) (`AI_Human.csv`).
  2. Run:
     ```powershell
     python train_text.py --csv AI_Human.csv --text_col text --label_col generated --max_rows 60000
     ```
  3. Outputs: `text_model.joblib` and `metrics_text.json`.

### B. Image Model Training (`train_image.py`)
Trained on Real vs AI-generated imagery using a transfer-learning adapted PyTorch ResNet-18 convolutional neural network.

- **Dataset Structure Expected**:
  ```
  data/
    train/
      REAL/  (authentic camera photographs)
      FAKE/  (Midjourney, Stable Diffusion, DALL-E images)
    test/
      REAL/
      FAKE/
  ```
  *(Or simply a single folder with `REAL/` and `FAKE/` subdirectories; the script automatically performs an 80/20 train/test split).*
- **Run Training**:
  ```powershell
  python train_image.py --data /path/to/dataset --epochs 3 --batch_size 64
  ```
  *(Note: The script automatically sets `num_workers=0` on Windows to avoid process spawn issues, and uses GPU CUDA if available).*
- **Outputs**: `image_model.pt` and `metrics_image.json`.

### Recommended: Free GPU Training on Google Colab
For large image datasets (e.g. Kaggle CIFAKE with 120,000 images), train on Google Colab:
1. Open a new notebook in Colab and set **Runtime -> Change runtime type -> GPU**.
2. Upload `train_text.py` and `train_image.py`.
3. Download Kaggle datasets:
   ```bash
   !kaggle datasets download -d birdy654/cifake-real-and-ai-generated-synthetic-images -p img --unzip
   !kaggle datasets download -d shanegerami/ai-vs-human-text -p txt --unzip
   ```
4. Run training:
   ```bash
   !python train_text.py  --csv txt/AI_Human.csv --text_col text --label_col generated
   !python train_image.py --data img --epochs 3
   ```
5. Download `text_model.joblib` and `image_model.pt` and place them directly into the root directory of this project.

---

## 3. API Endpoints Reference

| Method | Endpoint | Description | Sample Request / Body |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive `index.html` frontend | Browser access |
| `GET` | `/api/health` | Diagnostic status of service and loaded models | `curl http://127.0.0.1:7860/api/health` |
| `POST` | `/api/text` | Evaluates raw text string for AI likelihood | `{"text": "Sample sentence to test..."}` |
| `POST` | `/api/text-file` | Extracts and evaluates text from uploaded `.txt` or `.pdf` | `multipart/form-data` with `file` |
| `POST` | `/api/image` | Evaluates uploaded image (`.jpg`, `.png`, `.webp`) with ResNet-18 | `multipart/form-data` with `file` |

---

## 4. Deploying to Hugging Face Spaces (Free Cloud Hosting)

1. Create a new Space on [Hugging Face](https://huggingface.co/new-space) (Select **SDK: Docker**).
2. Upload all project files including `Dockerfile`, `requirements.txt`, `app.py`, `index.html`, `text_model.joblib`, and `image_model.pt` (use Git LFS for large checkpoint weights).
3. The Space will automatically build the container and deploy on port `7860`.
4. Your public API URL will be `https://USERNAME-SPACENAME.hf.space`.

---

## 5. Notes on Detection Accuracy & Ethics

No AI detector is 100% infallible:
- Highly formal, edited human writing or technical documentation can exhibit low perplexity.
- Heavy image compression or social media filters can alter sensor grain noise.
- VerifAI provides multi-signal transparency (combining neural outputs with explainable structural forensics) so users can evaluate evidence holistically rather than trusting a single opaque number.
