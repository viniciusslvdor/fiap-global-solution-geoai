# FIAP - Faculdade de Informática e Administração Paulista

<p align="center">
<a href= "https://www.fiap.com.br/"><img src="assets/logo-fiap.png" alt="FIAP - Faculdade de Informática e Administração Paulista" border="0" width=40% height=40%></a>
</p>

<br>

# Global Solution 2 - Geospatial ML API

## Grupo de Desenvolvimento

## Integrantes:
- Vinicius Salvador RM567159

### Tutor(a)
- Sabrina Otoni

## Professores:
### Coordenador(a)
- André Godoi Chiovato


## Descrição

Este projeto implementa uma POC de IA aplicada a dados geoespaciais, mais precisamente modelos de Machine Learning, para dois cenários:

1. Classificação automática de uso do solo com imagens de satélite (EuroSAT).
2. Detecção automática de navios em imagens orbitais (Airbus Ship Detection com YOLOv8).

A solução foi desenvolvida para apoiar a tomada de decisão em problemas reais de economia espacial, monitoramento ambiental e monitoramento marítimo.

## Imagens da Aplicação

### Detecção de navios

<p align="center">
	<img src="assets/ship_detection_0.jpg" alt="Predição de navios" width="80%" />
</p>

### Exemplo de predição de multiplos cenários

<p align="center">
	<img src="assets/val_batch0_pred.jpg" alt="Predição de navios com bounding boxes" width="80%" />
</p>

### Resultados de treinamento do detector

<p align="center">
	<img src="assets/results.png" alt="Curvas de treinamento do YOLOv8" width="80%" />
</p>


## Visão Geral da Arquitetura

Arquitetura em camadas:

1. Treinamento de modelos (Notebooks):
	 - `notebooks/eurosat_solo_classification.ipynb`
	 - `notebooks/spaceship_vision_ship_detection.ipynb`
2. Camada de serviços de ML (API):
	 - `src/app/ml/classifiers/land_use.py`
	 - `src/app/ml/detectors/ship_detector.py`
	 - `src/app/ml/registry.py`
3. Camada de API (FastAPI):
	 - roteamento versionado em `src/app/api/v1`
4. Persistência:
	 - SQLite em `solo_predictions.db`
5. Interface:
	 - Streamlit em `streamlit_app/app.py`

Fluxo resumido:

1. Usuário envia a imagem no Streamlit.
2. Streamlit chama endpoint da FastAPI.
3. Serviço de inferência executa o modelo registrado.
4. API retorna resultado (classe ou bounding boxes).
5. Resultado e metadados são salvos em SQLite.

## Exemplo de Uso

### 1) Classificação de uso do solo

1. Acesse a aba `Uso do solo` no Streamlit.
2. Envie uma imagem (`.tif`, `.jpg`, `.png`, etc.).
3. Receba:
	 - classe prevista
	 - confiança
	 - distribuição de probabilidades

### 2) Detecção de navios

1. Acesse a aba `Navios` no Streamlit.
2. Envie uma imagem orbital.
3. Receba:
	 - quantidade de navios detectados
	 - alerta de concentração
	 - imagem anotada com bounding boxes
	 - tabela com as detecções

## Stack Tecnologias

- Python 3.11
- TensorFlow / Keras
- PyTorch + Ultralytics YOLOv8
- FastAPI
- Streamlit
- SQLite
- Pandas / NumPy / Matplotlib / OpenCV
- Kaggle API / KaggleHub (download de dataset)

## Estrutura de Pastas

```text
global-solution-2/
	data/
		EuroSAT_MS/
		airbus_ship_detection/
	models/
		solo_eurosat.keras
		ship_detector/
			.../weights/best.pt
	notebooks/
		eurosat_solo_classification.ipynb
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

## Instalação e Configuração

### 1) Instalar dependências

```bash
poetry install
```

### 2) Garantir PyTorch com CUDA

Para inferência/treino com GPU NVIDIA no Windows:

```powershell
poetry run pip uninstall -y torch torchvision
poetry run pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

### 3) Subir API

```powershell
$env:PYTHONPATH="src"
poetry run uvicorn app.main:app --reload
```

### 4) Subir Streamlit

Em outro terminal:

```powershell
poetry run streamlit run streamlit_app/app.py
```

### 5) Dataset Airbus (opcional via API)

Se for baixar pelo Kaggle, configure `kaggle.json` na raiz do projeto ou em `%USERPROFILE%/.kaggle/`.

## Endpoints da API

- `GET /`:
	- status básico da API
- `GET /api/v1/health`:
	- healthcheck
- `GET /api/v1/models`:
	- lista de modelos registrados
- `POST /api/v1/predict/land-use-classifier`:
	- classificação de uso do solo
- `POST /api/v1/predict/ship-detector`:
	- inferência de detecção de navios (rota genérica)
- `POST /api/v1/detect/ship-detector`:
	- inferência dedicada de detecção de navios
- `GET /api/v1/predict/recent`:
	- histórico recente de inferências

Swagger UI:

- `/docs`

## Dashboard (Streamlit + Machine Learning)

O dashboard possui 4 abas:

1. `Uso do solo`:
	 - upload de imagem
	 - classe + confiança + probabilidades
2. `Navios`:
	 - upload de imagem
	 - bounding boxes, contagem e alerta
3. `Modelos`:
	 - modelos registrados no registry da API
4. `Historico`:
	 - últimas inferências persistidas no SQLite

## Licença

<img style="height:22px!important;margin-left:3px;vertical-align:text-bottom;" src="https://mirrors.creativecommons.org/presskit/icons/cc.svg?ref=chooser-v1"><img style="height:22px!important;margin-left:3px;vertical-align:text-bottom;" src="https://mirrors.creativecommons.org/presskit/icons/by.svg?ref=chooser-v1"><p xmlns:cc="http://creativecommons.org/ns#" xmlns:dct="http://purl.org/dc/terms/"><a property="dct:title" rel="cc:attributionURL" href="https://github.com/agodoi/template">MODELO GIT FIAP</a> por <a rel="cc:attributionURL dct:creator" property="cc:attributionName" href="https://fiap.com.br">Fiap</a> está licenciado sobre <a href="http://creativecommons.org/licenses/by/4.0/?ref=chooser-v1" target="_blank" rel="license noopener noreferrer" style="display:inline-block;">Attribution 4.0 International</a>.</p>
