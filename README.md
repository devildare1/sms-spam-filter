# SMS Spam Filtering

**Syed Abdul Muqeet Ayaz · Aysha Jannat Itlee**

A local desktop app and reproducible comparison of SMS spam classifiers using the UCI SMS Spam Collection.

## Start the app

Use Python 3.14 with Tk. On macOS, the standard Python.org installer includes Tk. In a terminal opened in this folder, run:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Paste an SMS, then select **Check message**. For likely spam, **Save spam** writes the message to `local/spam.sqlite3`. **Discard** clears it from the app. **View archive** opens saved messages. This app works on pasted text. It has no connection to your device's SMS inbox. The archive is stored locally as readable text.

## Reproduce the experiment

```sh
python experiment.py --jobs 2
python -m pip install jupyterlab
python -m jupyter lab SMS_Spam_Review.ipynb
```

The training command regenerates the fitted model, metrics, and four figures under `results/`. Open the notebook in the project's folder and run all cells to review the results. See [the report](REPORT.md) for results and design choices. The bundled model is a joblib artifact. Only load models from sources you trust.

The UCI dataset and original readme are included in `data/`. Dataset citation and paper information are in the report.

See [Extended evaluation](EXTENDED_EVALUATION.md) to reproduce the uncertainty estimates, character and sentence-embedding baselines, and external test.

## License

The original project software is available under the [MIT License](LICENSE).
The bundled UCI SMS Spam Collection retains its own terms in [the dataset readme](data/readme).
The external dataset and MiniLM encoder are obtained from their respective publishers under their terms.

## Project report

[Read the project report](SMS-Spam-Detection-IEEE-Paper.pdf).
