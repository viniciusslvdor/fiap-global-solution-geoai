# FIAP - Faculdade de Informática e Administração Paulista

<p align="center">
<a href= "https://www.fiap.com.br/"><img src="assets/logo-fiap.png" alt="FIAP - Faculdade de Informática e Administração Paulista" border="0" width=40% height=40%></a>
</p>

<br>

# Global Solution 2 - Geospatial ML API

## Development Group

## Members:
- Vinicius Salvador

### Tutor
- Sabrina Otoni

### Coordinator
- André Godoi Chiovato

## Description

This project implements a proof of concept for AI applied to geospatial data, using Machine Learning models for two scenarios:

1. Automatic land use classification from satellite images (EuroSAT).
2. Automatic ship detection in orbital images (Airbus Ship Detection with YOLOv8).

The solution supports decision making in real problems of the space economy, environmental monitoring and maritime surveillance. Model training happens in standalone notebooks, and the trained artifacts are served through a FastAPI service with a Streamlit interface on top for uploading images and inspecting results.

## Application Screenshots

### Ship detection

<p align="center">
	<img src="assets/ship_detection_0.jpg" alt="Ship detection prediction" width="80%" />
</p>

### Multiple scenario prediction example

<p align="center">
	<img src="assets/val_batch0_pred.jpg" alt="Ship detection prediction with bounding boxes" width="80%" />
</p>

### Detector training results

<p align="center">
	<img src="assets/results.png" alt="YOLOv8 training curves" width="80%" />
</p>

## Architecture Overview

The project is organized in layers:

1. Model training (notebooks):
	 - `notebooks/eurosat_land_use_classification.ipynb`
	 - `notebooks/spaceship_vision_ship_detection.ipynb`
2. ML service layer (API):
	 - `src/app/ml/classifiers/land_use.py`
	 - `src/app/ml/detectors/ship_detector.py`
	 - `src/app/ml/registry.py`
3. API layer (FastAPI):
	 - versioned routing under `src/app/api/v1`
4. Persistence:
	 - SQLite in `predictions.db`
5. Interface:
	 - Streamlit in `streamlit_app/app.py`

Summarized flow:

1. The user uploads an image in Streamlit.
2. Streamlit calls the FastAPI endpoint.
3. The inference service runs the registered model.
4. The API returns the result (class or bounding boxes).
5. The result and metadata are saved to SQLite.

## Usage Example

### 1) Land use classification

1. Open the `Land Use` tab in Streamlit.
2. Upload an image (`.tif`, `.jpg`, `.png`, etc.).
3. Receive:
	 - predicted class
	 - confidence
	 - probability distribution

### 2) Ship detection

1. Open the `Ships` tab in Streamlit.
2. Upload an orbital image.
3. Receive:
	 - number of ships detected
	 - concentration alert
	 - annotated image with bounding boxes
	 - table with the detections

## Tech Stack

- Python 3.11
- TensorFlow / Keras
- PyTorch + Ultralytics YOLOv8
- FastAPI
- Streamlit
- SQLite
- Pandas / NumPy / Matplotlib / OpenCV
- Kaggle API / KaggleHub (dataset download)

## Folder Structure

```text
global-solution-2/
	data/
		EuroSAT_MS/
		airbus_ship_detection/
	models/
		land_use_eurosat.keras
		ship_detector/
			.../weights/best.pt
	notebooks/
		eurosat_land_use_classification.ipynb
		spaceship_vision_ship_detection.ipynb
	src/
		app/
			api/
			core/
			db/
			ml/
			main.py
	streamlit_app/
		app.py
	predictions.db
	pyproject.toml
	README.md
```

## How to Run the Code

### 1) Install dependencies

```bash
poetry install
```

### 2) Ensure PyTorch has CUDA support

For GPU inference and training with an NVIDIA card on Windows:

```powershell
poetry run pip uninstall -y torch torchvision
poetry run pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

### 3) Start the API

```powershell
$env:PYTHONPATH="src"
poetry run uvicorn app.main:app --reload
```

### 4) Start Streamlit

In another terminal:

```powershell
poetry run streamlit run streamlit_app/app.py
```

### 5) Airbus dataset (optional, via API)

To download it from Kaggle, set up `kaggle.json` at the project root or in `%USERPROFILE%/.kaggle/`.

## API Endpoints

- `GET /`:
	- basic API status
- `GET /api/v1/health`:
	- health check
- `GET /api/v1/models`:
	- list of registered models
- `POST /api/v1/predict/land-use-classifier`:
	- land use classification
- `POST /api/v1/predict/ship-detector`:
	- ship detection inference (generic route)
- `POST /api/v1/detect/ship-detector`:
	- dedicated ship detection inference
- `GET /api/v1/predict/recent`:
	- recent inference history

Swagger UI:

- `/docs`

## Dashboard (Streamlit + Machine Learning)

The dashboard has 4 tabs:

1. `Land Use`:
	 - image upload
	 - class + confidence + probabilities
2. `Ships`:
	 - image upload
	 - bounding boxes, count and alert
3. `Models`:
	 - models registered in the API registry
4. `History`:
	 - latest inferences persisted in SQLite

## Note on Notebook Outputs

The notebook code and markdown are in English, but the cell outputs currently shown (prints, tables, plots) come from the last run of the older Portuguese version of the notebooks. Re-run the notebooks end to end to get outputs that match the current English code.

## Release History

* 0.1.0 - 31/08/2026
	* Initial version with land use classification, ship detection, FastAPI service and Streamlit dashboard.

## License

<img style="height:22px!important;margin-left:3px;vertical-align:text-bottom;" src="https://mirrors.creativecommons.org/presskit/icons/cc.svg?ref=chooser-v1"><img style="height:22px!important;margin-left:3px;vertical-align:text-bottom;" src="https://mirrors.creativecommons.org/presskit/icons/by.svg?ref=chooser-v1"><p xmlns:cc="http://creativecommons.org/ns#" xmlns:dct="http://purl.org/dc/terms/"><a property="dct:title" rel="cc:attributionURL" href="https://github.com/agodoi/template">FIAP GIT MODEL</a> by <a rel="cc:attributionURL dct:creator" property="cc:attributionName" href="https://fiap.com.br">Fiap</a> is licensed under <a href="http://creativecommons.org/licenses/by/4.0/?ref=chooser-v1" target="_blank" rel="license noopener noreferrer" style="display:inline-block;">Attribution 4.0 International</a>.</p>
