# XAI


## Methods
The project compares two post-hoc explanation methods for text classification:
- **LIME**
- **Anchors**

## Files
- `xai_toxicity_demo.py` - main Python script
- `requirements.txt` - required packages
- `sample_data/jigsaw_sample.csv` - small runnable demo dataset
- `outputs/` - explanation outputs after running the script

## Dataset
The script expects a CSV file with at least these columns:
- `comment_text`
- `toxic`

By default, it uses the included demo file:

```bash
sample_data/jigsaw_sample.csv
```


## Installation

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python xai_toxicity_demo.py --data_path ./sample_data/jigsaw_sample.csv --sample_index 0 --output_dir ./outputs
```

## Output
The script:
1. loads the dataset,
2. trains a TF-IDF + Logistic Regression classifier,
3. evaluates the model,
4. generates a **LIME** explanation,
5. generates an **Anchors** explanation,
6. saves a JSON summary and HTML output for LIME.

## Code availability
GitHub repository:
`https://github.com/Florenzoterdenge/xai-github`