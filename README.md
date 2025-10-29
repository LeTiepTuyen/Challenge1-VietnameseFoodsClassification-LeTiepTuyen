# Vietnamese Food Classifier

Professional, production-ready README for Challenge 1: Vietnamese Foods Classification.

## Overview

This repository contains a small Flask web application that performs image-based classification of Vietnamese food. The provided model (`vietnamese_food_classifier.h5`) classifies uploaded images into three categories (Vietnamese dishes). The model used by the app was trained in Google Colab and exported as an HDF5 (`.h5`) file.

Key features:
- Simple web UI to upload an image and view prediction results.
- REST endpoint to POST images and get JSON predictions.
- Lightweight Flask server suitable for local testing and small demos.

## Project structure

```
c:\Challenge1-VietnameseFoodsClassification-LeTiepTuyen
├─ app.py                      # Flask application and prediction logic
├─ vietnamese_food_classifier.h5# Trained Keras/TensorFlow model (trained on Google Colab)
├─ requirements.txt            # Python dependencies (Flask, numpy, tensorflow-cpu recommended)
├─ templates/
│  └─ index.html               # Web UI for uploading images and showing results
├─ uploads/                    # Saved uploaded images (created at runtime)
└─ README.md                   # This file
```

## Model information

- Model file: `vietnamese_food_classifier.h5` (present in project root).
- Training environment: Google Colab (model exported to `.h5`).
- Expected input size: 150 x 150 pixels (RGB).
- Class names (order matters): the application expects class probabilities in the same order as `CLASS_NAMES` defined in `app.py`. By default the app uses:

```
CLASS_NAMES = ['Banh beo', 'Banh mi', 'Com tam']
```

If you trained the model yourself, ensure the class ordering and preprocessing (resizing and scaling) match the application.

## Requirements

The project is Python-based. A minimal `requirements.txt` is provided. On Windows desktop, `tensorflow-cpu` is recommended unless you have GPU support configured.

- Python 3.8+ recommended
- See `requirements.txt` (example contents):

```
Flask
numpy
tensorflow-cpu        # or `tensorflow` if you need GPU support
```

## Quickstart (Windows - PowerShell)

1. Create and activate a virtual environment:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
# or use: venv\Scripts\activate (cmd)
```

2. Upgrade pip and install dependencies:

```powershell
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

3. Ensure `vietnamese_food_classifier.h5` is in the project root (the app expects the exact filename `vietnamese_food_classifier.h5`). If you trained the model on Google Colab, download the `.h5` and copy it here.

4. Run the Flask server:

```powershell
python app.py
```

5. Open the web UI in your browser:

http://127.0.0.1:8080/

Note: `app.py` runs on port 8080 by default.

## API Endpoints

- GET `/` — Serve the web UI (renders `templates/index.html`).
- POST `/` — Accept multipart/form-data with a `file` field; returns JSON with prediction, class probabilities, confidence, and a path to the saved upload.
- GET `/uploads/<filename>` — Serve uploaded images saved on the server.
- GET `/health` — Health check endpoint returning JSON status information (TensorFlow availability, model loaded flag, classes, etc.).

Example curl request (replace `image.jpg` with your file):

```bash
curl -F "file=@image.jpg" http://127.0.0.1:8080/
```

## How the app works (brief)

- The app receives an uploaded image and saves it under `uploads/` with a timestamped filename.
- The image is resized to 150x150 and normalized (pixel values scaled to [0,1]).
- The app loads `vietnamese_food_classifier.h5` (Keras) and runs a prediction.
- The response includes a predicted label, the class probability vector, and a confidence score.

## Important notes & troubleshooting

- TensorFlow import: `app.py` checks for TensorFlow and will print a message if the import fails. On Windows, prefer `tensorflow-cpu` unless you configured CUDA/cuDNN and installed the GPU-enabled `tensorflow` package.
- Model file path: `app.py` uses `MODEL_PATH = os.path.join(BASE_DIR, 'vietnamese_food_classifier.h5')`. Make sure the filename matches exactly.
- Input shape: If your model expects a different input size or channel order, update the `IMG_HEIGHT`, `IMG_WIDTH` and preprocessing logic in `app.py` accordingly before using the model.
- Class ordering: The app uses a hard-coded `CLASS_NAMES` list. If your trained model outputs probabilities in a different index ordering, update `CLASS_NAMES` to match.
- Memory/GPU: `app.py` disables visible GPU devices by default in the code snippet to avoid memory issues on some systems. Edit or remove that configuration if you need GPU acceleration.

## Security & deployment notes

- This repository is intended for local development and demos. Do not deploy this server to production without applying security hardening (authentication, input validation, storage limits, HTTPS, containerization).
- For production: wrap the model server behind a WSGI server (Gunicorn/uvicorn) and reverse proxy (nginx), and consider model serving options (TensorFlow Serving, TorchServe, or a cloud inference endpoint).

## Attribution

Model trained on Google Colab. Web UI and Flask wiring implemented as part of Challenge 1.

## License

Include a license if you intend to share this publicly (e.g., MIT). This repository does not include a license file by default.

## Contact / Next steps

- If you want, I can:
  - Add a small Dockerfile to containerize the app.
  - Add a minimal automated test for the `/health` endpoint.
  - Add usage examples (Postman collection) or convert the UI to support live camera preview.

---

Generated README for Challenge 1 — Vietnamese Foods Classification.
