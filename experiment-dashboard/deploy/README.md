# Experiment Dashboard

Streamlit dashboard for comparing training histories and evaluation metrics
across experiment groups and seeds.

## Run locally

From this directory, install the dependencies and start Streamlit.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Streamlit Community Cloud

Select the GRAPO repository and the `main` branch. Set the main file path to
`experiment-dashboard/deploy/app.py`. The app reads its protocol and data
relative to that file. No environment variables or model checkpoints are needed.
Choose the app visibility before deploying.

## Data snapshot

The bundled data contains numeric training metrics, evaluation aggregates and
per-evaluation-seed metrics, and selected configuration fields. Training
histories are compressed. Raw logs, generated examples, local paths and
credentials are excluded from the snapshot. The dashboard can download the
values displayed in its charts.

The snapshot is static. To rebuild it from the original local data, run
`python experiment-dashboard/prepare_publish.py` from the repository root.
The local source data is excluded from Git. Review the generated files and
their intended audience before committing a new snapshot.
