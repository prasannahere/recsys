# H&M Personalized Recommendations

Two-stage recommender on the H&M transactions dataset: **implicit ALS** retrieval (top-200 candidates) followed by a **LightGBM LambdaMART** re-ranker, evaluated on a 7-day temporal holdout (NDCG@12, MAP@12, Recall@K).

## Notebook

[`gpu-als-end-to-end.ipynb`](gpu-als-end-to-end.ipynb) is the full pipeline: data loading, temporal split, GPU ALS, point-in-time ranker features over chronological supervision windows, LambdaMART training with early stopping, and evaluation against raw ALS. It is self-contained and runs on Google Colab (GPU runtime) with the H&M CSVs on Drive.

## Package

```
configs/als.yaml       # data split, ALS, ranker and evaluation settings
src/data/              # loading, temporal split, ID mappings
src/features/          # interaction weighting
src/retrieval/         # ALS and popularity candidate generation
src/ranking/           # LambdaMART ranker and ALS features
src/evaluation/        # ranking metrics
src/pipelines/         # train / evaluate CLIs
training/als/          # container job (Vertex AI / Cloud Run GPU)
training/scripts/      # build and submit helpers for the container job
```

```bash
pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1

python -m src.pipelines.train_als --config configs/als.yaml
python -m src.pipelines.evaluate_als --config configs/als.yaml
python -m src.pipelines.train_ranker --retriever als --config configs/als.yaml --load-retrieval
python -m src.pipelines.compare_retrievers --retrievers popularity,als
```

Data: place the Kaggle file at `data/raw/transactions_train.csv`.

On macOS, install OpenMP for LightGBM with `brew install libomp`.
