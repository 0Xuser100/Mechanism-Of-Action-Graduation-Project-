# Mechanism of Action (MoA) Prediction

![Mechanism of Action Prediction](assets/banner.webp)

Graduation project, Menoufia University (2024). A web application that predicts a drug's **mechanisms of action** from how cells respond to it: upload gene-expression and cell-viability measurements, get the probability of each of **206 MoA targets**, explore the data and download the predictions.

Built on the Kaggle [Mechanisms of Action (MoA) Prediction](https://www.kaggle.com/c/lish-moa) dataset: 772 gene-expression features, 100 cell-viability features and treatment metadata per sample, with 206 binary targets per sample (multi-label).

## Highlights

- **Representation learning**: two autoencoders compress 772 gene features → 420 and 100 cell features → 75 before classification.
- **Multi-label neural network** with a log-prior output bias, label smoothing and a cyclical learning-rate schedule.
- **Robust validation**: iterative stratification for multi-label data, 7 folds × 3 seeds = **21 models** averaged at inference.
- **Second model family**: XGBoost on the same encoded features (`MultiOutputClassifier`) with tuned hyperparameters.
- **Full product, not just a notebook**: Flask API for prediction, previews, interactive Plotly charts and CSV download, plus a Next.js web app.

## System design

```mermaid
flowchart LR
    U[Researcher] --> FE[Next.js web app<br/>upload · results · insights]
    FE -->|HTTP :5000| API[Flask API]
    subgraph Inference["Flask server"]
        API --> PP[Preprocess<br/>label-encode cp_type / time / dose]
        PP --> EG[Gene encoder<br/>772 → 420]
        PP --> EC[Cell encoder<br/>100 → 75]
        EG & EC --> X[498 features]
        X --> ENS[21 networks<br/>3 seeds × 7 folds]
        ENS --> AVG[Average + clip<br/>0.0005 – 0.9995]
        AVG --> OUT[206 MoA probabilities]
        OUT --> VIZ[Plotly charts<br/>top / lowest 20 MoAs,<br/>feature distributions]
    end
    OUT --> CSV[(prediction.csv)]
```

### Training pipeline

```mermaid
flowchart LR
    D[Kaggle train set] --> AE1[Train gene autoencoder<br/>772 → 420, MSE]
    D --> AE2[Train cell autoencoder<br/>100 → 75, MSE]
    AE1 & AE2 --> F[Encoded features + treatment metadata]
    F --> CV[Iterative stratification<br/>7 folds × seeds 34, 9, 18]
    CV --> NN[Dense network per fold<br/>early stopping on log loss]
    F --> XGB[XGBoost<br/>MultiOutputClassifier]
    NN --> M[(21 saved models)]
```

## Core logic (pseudocode)

**Training** (`autoencoder + neural network/autoencoder-neural-network.ipynb`):

```text
gene_encoder = train_autoencoder(gene_features: 772 -> 512 -> 420 (code) -> 772, loss = MSE)
cell_encoder = train_autoencoder(cell_features: 100 -> 90  -> 75  (code) -> 100, loss = MSE)
X = [label_encode(cp_type, cp_time, cp_dose), gene_encoder(gene), cell_encoder(cell)]   # 498 columns

for seed in [34, 9, 18]:
    for train, val in IterativeStratification(n_splits = 7).split(X, Y):        # multi-label aware
        model = Dropout(0.3) -> Dense(2048, relu) -> BN -> Dropout(0.5)
                -> Dense(1024, relu) -> BN -> Dropout(0.5)
                -> Dense(512) -> BN -> Dropout(0.3)
                -> Dense(206, sigmoid, bias = log(mean(Y)))                   # start at the label prior
        compile(Adam(1e-5), BinaryCrossentropy(label_smoothing = 0.001))
        fit(train, val, epochs = 192, batch = 128,
            lr = cyclical schedule (16-epoch cycles, decaying amplitude),
            early_stop on val log loss with predictions clipped to [0.0005, 0.9995])
        save model                                                            # 21 models total
```

**Inference** (`flask-server/server.py`, `POST /upload`):

```text
on upload(csv):
    X = preprocess(csv)                          # same encoding + both encoders
    y = mean(model.predict(X) for model in the 21 fold models)
    y = clip(y, 0.0005, 0.9995)                  # bounded probabilities, as in training
    prediction = [sig_id] + y rounded to 5 decimals
    keep prediction for /preview, /download, /top_20_json, /lowest_20_json, /visualize
```

## Design decisions

| Decision | Why |
|---|---|
| Autoencoders before the classifier | 872 noisy, correlated features compress to 495 dense ones; the network trains faster and overfits less |
| Iterative stratification | Many of the 206 labels are rare; plain K-fold leaves some folds with no positives for a label |
| Output bias initialised to the log prior | Training starts from realistic probabilities for rare labels instead of 0.5 |
| Clip predictions to [0.0005, 0.9995] | Log loss punishes confident mistakes without bound; clipping caps that cost |
| 21-model ensemble | Averaging across folds and seeds reduces variance on a small, imbalanced dataset |
| Separate Flask API and web app | The model stays in Python; the UI can change without touching inference |

## Results

The two best of the many models trained were the autoencoder + neural network and autoencoder + XGBoost. Their Kaggle scores (multi-label log loss) are in the screenshots:

| Autoencoder + neural network | Autoencoder + XGBoost |
|---|---|
| ![ANN Kaggle score](<autoencoder + neural network/Screenshot from 2024-05-20 23-20-05.png>) | ![XGBoost Kaggle score](xgboost/xgboost_autoencoder/score.png) |

Training history of the network (mean over the 21 runs):

![Training history](<autoencoder + neural network/__results___16_1.png>)

## API

| Method | Endpoint | Returns |
|---|---|---|
| `POST` | `/upload` | Runs the prediction for the uploaded CSV |
| `GET` | `/preview` | Predictions as records, with column order |
| `GET` | `/dataset_details` | Name, rows, columns and data points of the upload |
| `GET` | `/download` | `prediction.csv` |
| `GET` | `/top_20_json`, `/lowest_20_json` | Plotly bar charts of the most and least predicted MoAs |
| `GET` | `/visualize?name_column=cp_type\|cp_time\|cp_dose\|gene_expression\|cell_viability` | Plotly chart for that feature group |

## Run it

Requires Python 3.10+ and Node.js 18+.

```bash
pip install -r requirements.txt
python flask-server/server.py               # API on http://localhost:5000
```

Model files and `sample_submission.csv` are read relative to the repository root; set `MOA_ROOT` to load them from somewhere else.

```bash
cd landing-page-main
npm install
npm run dev                                 # web app on http://localhost:3000
```

A video walkthrough of the web app is in the repository root (`2024,_3_19_17_pm_(copy) (1080p).mp4`).

![Web app](<Screenshot 2024-07-12 000419.png>)

## Repository layout

```text
.
├── autoencoder + neural network/   # training notebook, encoders, 21 fold models (deployed)
├── autoencoder + random forest/    # encoder + classifier-chain experiment
├── xgboost/                        # XGBoost baseline and XGBoost on encoded features
├── EDA + Ml models/                # exploratory analysis and first classical models
├── flask-server/server.py          # prediction and visualisation API
├── landing-page-main/              # Next.js web app
├── Educational Docs/               # project report
└── sample_submission.csv           # column template for the 206 targets
```

## Credits

Team graduation project, Menoufia University, Egypt. Originally developed in [Xmen3em/Mechanism-Of-Action-Graduation-Project-](https://github.com/Xmen3em/Mechanism-Of-Action-Graduation-Project-).
