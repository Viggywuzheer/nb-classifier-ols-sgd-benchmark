# Naive Bayes Text Classifier & Time Series OLS/SGD Benchmark

Two from-scratch NumPy implementations built as coursework, cleaned up for reference:
1. A Bernoulli Naive Bayes classifier for bag-of-words document classification,
   using MAP estimation with a Beta prior.
2. A benchmark comparing closed-form OLS (via linear system solve) against batch
   per-sample SGD for time series prediction, including timing comparisons.

## Contents
- `naive_bayes.py` — NB parameter estimation, prediction, and error evaluation
- `time_series.py` — data loading, OLS solver, SGD solver, MSE/timing comparison

## Naive Bayes
**Method:** MAP estimation of P(word | class) under a Beta(2,2) prior on each
Bernoulli parameter; classification via log-posterior comparison.
**Result:** test classification error = 0.3607%

## Time Series (OLS vs SGD)
**Setup:** predicts next timestep from the D previous timesteps, D=10.
**Note:** SGD here is a strict per-sample update loop (not batched/vectorized),
by design, to make the OLS-vs-SGD timing comparison direct.
| Method | Test MSE | Fit time |
|---|---|---|
| OLS (closed-form) | 0.24768574933729642 | 0.0026374580338597298s |
| SGD (20 epochs)   | 0.34204075180641574 | 3.3247044580057263s |

## Data
Not included in this repo. 

## Running it
```bash
pip install -r requirements.txt
python naive_bayes.py
python time_series.py
```
