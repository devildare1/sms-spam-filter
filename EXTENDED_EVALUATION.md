# Extended evaluation

The extended experiment keeps the original UCI held-out split. It records 15 outer-fold scores per model, Wilson intervals for held-out precision and recall, bootstrap intervals for held-out F1, and recall with Wilson intervals on a separate corpus of reported scams. The desktop app uses the original stemmed word model.

Run these commands from the project directory after installing the original requirements.

```sh
python -m pip install onnxruntime==1.32.0 tokenizers==0.23.3
mkdir -p evaluation-inputs/minilm
source_url=https://raw.githubusercontent.com/reportsmishing/Smishing-Dataset-IMC25/a6175560b57387199871e51fbef6bc523d2516b4
curl -fL "$source_url/dataset/final_dataset_output.csv" -o evaluation-inputs/external.csv
encoder_url=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
curl -fL "$encoder_url/tokenizer.json" -o evaluation-inputs/minilm/tokenizer.json
curl -fL "$encoder_url/onnx/model.onnx" -o evaluation-inputs/minilm/model.onnx
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python extended_evaluation.py --external evaluation-inputs/external.csv --encoder evaluation-inputs/minilm
```

The output is `results/extended_metrics.json`. The external text and encoder assets are downloaded from their original publishers. The project does not bundle those inputs.
