# Steel Surface Defect Classification — NEU Dataset

A deep learning pipeline to classify hot-rolled steel strip surface defects into 6 categories using a fine-tuned ResNet18. Built with PyTorch and served via a Streamlit web UI.

## Defect Classes

| Class | Count | Description |
|---|---|---|
| Crazing | 300 | Fine web-like cracks from thermal fatigue |
| Inclusion | 300 | Foreign material trapped during casting |
| Patches | 300 | Irregular smooth/rough regions |
| Pitted Surface | 300 | Small craters from acid pickling |
| Rolled-in Scale | 300 | Oxide scale pressed in during rolling |
| Scratches | 300 | Linear marks from mechanical contact |

**Total: 1,800 images** (200×200 px, grayscale)

## Tech Stack

- **Framework:** PyTorch + Torchvision
- **Model:** ResNet18 (pre-trained ImageNet, fine-tuned)
- **Training:** AdamW + CosineAnnealingLR + AMP + Early Stopping
- **Evaluation:** scikit-learn, matplotlib, seaborn
- **UI:** Streamlit (dark industrial theme)

## Setup

```bash
# 1. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download dataset
python download_data.py
```

## Training

```bash
# Full training (30 epochs, auto early stopping)
python -m src.train

# Custom settings
python -m src.train --epochs 50 --batch_size 16 --lr 1e-4 --patience 15
```

## Evaluation

```bash
python -m src.evaluate --checkpoint checkpoints/best_model.pth
```

Generates:
- `reports/confusion_matrix.png`
- `reports/sample_predictions.png`

## Web UI

```bash
streamlit run app.py
```

Upload a steel surface image and get instant defect classification with severity guidance.

## Project Structure

```
├── README.md
├── requirements.txt
├── download_data.py           # Dataset downloader
├── app.py                     # Streamlit web UI
├── src/
│   ├── __init__.py
│   ├── dataset.py             # Transforms, DataLoaders
│   ├── model.py               # ResNet18 classifier
│   ├── train.py               # Training pipeline
│   └── evaluate.py            # Test metrics & visualizations
├── data/NEU-CLS/              # Dataset (auto-created)
├── checkpoints/               # Saved models
└── reports/                   # Evaluation outputs
```

## Dataset Citation

> Song, K. and Yan, Y., "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," Applied Surface Science, vol. 285, pp. 858-864, 2013.

Dataset: [NEU Surface Defect Database](http://faculty.neu.edu.cn/songkechen/en/zdylm/263265/list/index.htm)
