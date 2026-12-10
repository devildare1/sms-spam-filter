# SMS Spam Filtering

**Syed Abdul Muqeet Ayaz and Aysha Jannat Itlee**

This project compares SMS spam classifiers on the UCI SMS Spam Collection and evaluates them on a separate set of reported scams.

## Clone and set up

Install Git and Python 3.14. Use a 64-bit Python installation. The original experiments ran on macOS with Apple silicon. Installing packages and downloading the external inputs requires internet access.

```sh
git clone https://github.com/devildare1/sms-spam-filter.git
cd sms-spam-filter
```

On macOS or Linux:

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the remaining commands from the project directory. In PowerShell, substitute `.\.venv\Scripts\python.exe` for `python`.

## Reproduce the final report

### 1. Run the original UCI comparison

```sh
python experiment.py --jobs 2
```

This uses the UCI dataset included in `data/SMSSpamCollection`. It regenerates `results/metrics.json`, the fitted desktop model, and four figures in `results/`.

### 2. Run the extended evaluation

Install the extra dependencies for the sentence-embedding model:

```sh
python -m pip install onnxruntime==1.32.0 tokenizers==0.23.3
```

Create the input directory and download the external dataset, tokenizer, and encoder. The URLs pin the input files to the revisions used in the experiment. On Windows PowerShell, use `curl.exe` in place of `curl`.

```sh
python -c "from pathlib import Path; Path('evaluation-inputs/minilm').mkdir(parents=True, exist_ok=True)"
curl -fL https://raw.githubusercontent.com/reportsmishing/Smishing-Dataset-IMC25/a6175560b57387199871e51fbef6bc523d2516b4/dataset/final_dataset_output.csv -o evaluation-inputs/external.csv
curl -fL https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/tokenizer.json -o evaluation-inputs/minilm/tokenizer.json
curl -fL https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model.onnx -o evaluation-inputs/minilm/model.onnx
python extended_evaluation.py --external evaluation-inputs/external.csv --encoder evaluation-inputs/minilm
```

Allow several minutes for model fitting and embedding extraction. The output, `results/extended_metrics.json`, contains the 15 validation scores per model, held-out metrics and confidence intervals, and recall on the external corpus. The scripts fix the split and inner search seed at **42** and the repeated outer folds and bootstrap seed at **2026**.

### 3. Check the results

In `results/extended_metrics.json`, verify that `test_n` is **1,032** and `external_n` is **15,530**. Under `rows`, the character TF-IDF SVM should have about **99.13% test accuracy** and **96.36% spam F1**. Word TF-IDF with logistic regression should have about **53.18% external recall**. The JSON stores these scores as fractions between 0 and 1.

[Read the project report](SMS-Spam-Detection-IEEE-Paper.pdf).

## Optional notebook and desktop app

To browse the original UCI results in the notebook:

```sh
python -m pip install jupyterlab
python -m jupyterlab SMS_Spam_Review.ipynb
```

To try the local desktop app, use a Python installation with Tk and run `python app.py`. Paste a message and select **Check message**. **Save spam** writes flagged messages to `local/spam.sqlite3` as readable text. **Discard** clears the message from the app. **View archive** shows saved messages.

## Contributors

- [Syed Abdul Muqeet Ayaz](https://github.com/devildare1) led the software implementation and experiments.
- [Aysha Jannat Itlee](https://github.com/AyshajItlee) led the report, documentation, and presentation.

## License

The original project software is available under the [MIT License](LICENSE).
The bundled UCI SMS Spam Collection retains its own terms in [the dataset readme](data/readme).
The external dataset and MiniLM encoder are obtained from their respective publishers under their terms.


Note: This project would take around **10 minutes** to set up. 
