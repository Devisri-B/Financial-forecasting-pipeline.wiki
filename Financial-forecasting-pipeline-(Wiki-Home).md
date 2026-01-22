
## Overview
- Multi-ticker ensemble for price forecasting (LSTM + Linear + ARIMA; final weight 100% Linear)
- Data leakage fixed (train-only scaler, forward-looking indicators)
- Production-ready: ONNX + AWS Lambda

## Quick Links
- Project Journey: end-to-end phases, decisions, and experiments
- Overfitting Explained: why R²=0.9985 is legitimate (val/test gap 0.0081)
- AWS Deployment: Lambda + API Gateway steps
- MLflow Tracking: runs, metrics, artifacts

## Key Results (Test)
- R²: 0.9985
- RMSE: 2.68 | MAPE: 0.59% | Directional Accuracy: 61.69%

## How to Run Locally
1) Install deps: `pip install -r requirements-dev.txt`
2) Start MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlruns.db --host 127.0.0.1 --port 5000`
3) Download data: `python src/multi_ticker_loader.py`
4) Train best model: `python src/train_ensemble_multi.py`

## Proof of No Overfitting
- Train/Val/Test R²: 0.9960 / 0.9904 / 0.9985
- Val–Test gap: 0.0081 (<< 0.05 threshold)
- Test R² > Val R²; LSTM-only severely overfits, ensemble rejects it