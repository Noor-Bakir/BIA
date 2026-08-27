# BIA — Evolutionary Feature Selection Benchmark

BIA is a research-oriented feature-selection framework that compares a Genetic Algorithm (GA) with classical filter, embedded, and recursive feature-selection methods for supervised classification.

## Why this version is different

The original implementation evaluated preprocessing and feature selection before cross-validation. That can leak information from validation folds into model selection and inflate reported performance.

Version 2 moves preprocessing and feature-selection steps into scikit-learn pipelines for the classical baselines and makes the GA evaluation reproducible with seeded, stratified cross-validation.

### Core methods

- Genetic Algorithm
- Random Forest embedded selection
- Chi-square filter
- Mutual information
- ANOVA F-test
- L1 Logistic Regression
- Recursive Feature Elimination (RFE)
- Variance threshold

## GA objective

For a selected feature subset \(S\):

`fitness = CV_accuracy - lambda * (|S| / |F|)`

where `F` is the complete feature set and `lambda` controls the complexity penalty.

The GA uses:

- binary chromosomes
- tournament selection
- single-point crossover
- bit-flip mutation
- elitist global best tracking
- early stopping by patience
- deterministic random seed
- fitness memoization

## Experimental integrity

BIA v2 follows several rules:

1. Imputation and scaling are fitted inside CV folds.
2. Classical feature selectors are fitted inside CV pipelines.
3. Evaluation uses stratified, shuffled CV with a fixed seed.
4. Dataset identity and method parameters are included in cache keys.
5. There is no arbitrary 20-feature truncation.
6. Remote URL ingestion is disabled to avoid SSRF risk.
7. Production mode never enables Flask debug mode.

### Important limitation

The GA's optimization score is an **inner cross-validation objective**. It should not be presented as an unbiased estimate of generalization performance after the GA has searched the full dataset.

For a publishable benchmark, add **nested cross-validation**: run the complete feature-selection search inside each outer training fold and evaluate the selected subset only on that fold's held-out test set.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

For production:

```bash
gunicorn --workers 2 --threads 2 --timeout 120 app:app
```

## API

- `GET /api/health`
- `POST /api/generate`
- `POST /api/upload`
- `POST /api/ga`
- `POST /api/traditional/run`
- `POST /api/run_all`
- `POST /api/compare`
- `GET /api/cache/status`
- `POST /api/cache/clear_all`

## Portfolio positioning

Do not describe BIA as "state-of-the-art" or claim that the GA is superior until experiments demonstrate it.

A defensible description is:

> **A leakage-aware evolutionary feature-selection benchmark comparing a Genetic Algorithm with classical statistical and model-based selection methods.**

## Roadmap

- [ ] Nested cross-validation benchmark
- [ ] Multiple public datasets
- [ ] Repeated CV with confidence intervals
- [ ] Runtime and feature-reduction analysis
- [ ] Experiment export to CSV/JSON
- [ ] Modern Next.js dashboard
- [ ] Docker deployment
