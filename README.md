# BhashaShield

**Cyberbullying detection in Standard Bangla and the Chattogram, Sylheti and Noakhali dialects.**

CSE299 Junior Design Project, North South University, Fall 2026.
Team: Zesun Thakur, Ahidul Hasan Dipu, Yameen Iftekhar. Faculty advisor: Dr. Nabil Bin Hannan.

BhashaShield reads one sentence, written in Standard Bangla or in one of three regional dialects, and says whether it is **bullying** or **not bullying**. A small web app lets you type a sentence and see the answer from two models side by side.

## The two models

| Model | Trained on | Purpose |
|---|---|---|
| **Chorus** (Model A) | all four forms of every sentence (Standard, Chittagonian, Sylheti, Noakhali) | the main detector |
| **Solo** (Model B) | Standard Bangla only | comparison, to measure how much dialect training text helps |

## How it works

1. **Words:** TF-IDF weights of Bangla words and word pairs (1 to 2 grams, at most 5,000 features, minimum document frequency 2).
2. **Meaning:** the [CLS] vector (768 numbers) of [BanglaBERT](https://huggingface.co/csebuetnlp/banglabert), used as a fixed feature extractor.
3. **Fusion:** the BanglaBERT vector is standardised, multiplied by **0.05**, and placed beside the TF-IDF features.
4. **Classifier:** one scikit-learn Logistic Regression. A text is labelled bullying if its probability is at least 0.5.

## Results (5-fold cross-validation, split by sentence ID)

F1 score on held-out sentences. The four forms of a sentence always stay in the same fold.

| Form | Chorus | Solo |
|---|---|---|
| Standard Bangla | 0.850 | 0.845 |
| Chittagonian | 0.891 | 0.712 |
| Sylheti | 0.843 | 0.792 |
| Noakhali | 0.841 | 0.800 |
| **Average** | **0.856** | **0.787** |

Checking one sentence with both models takes about 17 ms on an Apple M1 laptop. The notebook also reports tests on 2,000 unseen Standard Bangla comments and on BD-SHS, and a comparison with simple baselines. These tests are in Standard Bangla only, so the dialect scores above come from cross-validation on our own data.

## Repository contents

```
BhashaShield/
  README.md
  requirements.txt
  app.py                               Flask web app (port 5050)
  make_launcher.py                     makes a double-click launcher on macOS
  notebooks/
    BhashaShield_model.ipynb           the whole pipeline, 9 cells, run in order
```

| Notebook cell | What it does |
|---|---|
| 1 | Loads the dataset and the fixed folds |
| 2 | Computes and caches the BanglaBERT vectors |
| 3 | Defines the final design (TF-IDF + scaled BanglaBERT + Logistic Regression) |
| 4 | 5-fold comparison of Chorus and Solo |
| 5 | Trains the final models on all 1,000 sentences and saves them |
| 6 | Typed-sentence checker |
| 7 | Test on 2,000 unseen comments |
| 8 | Test on BD-SHS |
| 9 | Benchmark against simple methods; speed and size |

## The data and models are not included

The dataset (1,000 Standard Bangla sentences, each rewritten by native speakers into three dialects), the cached features and the trained models are **not** published. To run the notebook, create this layout next to `app.py`:

```
data/final_dataset_4forms.csv    columns: id, label, standard, chittagonian, sylheti, noakhali
data/folds.csv                   columns: id, fold   (5 folds, split by sentence id)
data/external_test_2000.csv      optional outside test, columns: id, label, category, text
data/external_test_bdshs.csv     optional outside test, columns: id, label, category, text
```

`features/`, `models/` and `results/` are created by the notebook.

The Standard Bangla comments come from the public Facebook corpus of Ahmed et al. ([arXiv:2102.02478](https://arxiv.org/abs/2102.02478)). The second outside test uses BD-SHS (Romim et al., LREC 2022). Please get both from their authors.

## Run it

```bash
conda create -n bhashashield python=3.11
conda activate bhashashield
pip install -r requirements.txt

jupyter notebook notebooks/BhashaShield_model.ipynb    # run cells 1 to 9 in order
python app.py                                          # then open http://127.0.0.1:5050
```

- BanglaBERT is downloaded from Hugging Face on first use. On an Apple-silicon Mac it runs on the GPU (MPS); otherwise it runs on CPU.
- Run `app.py` as a script (`python app.py`), not by importing it: the saved models refer to the tokenizer function defined in that file.
- The app uses port **5050** because macOS AirPlay already uses 5000.
- On macOS, run `make_launcher.py` once (from a notebook cell or `python make_launcher.py` in the project folder) to create `BhashaShield.command`, a double-click launcher.

## Limitations

- Small dataset (1,000 sentences, 4,000 texts).
- The dialect texts are rewrites of Standard Bangla comments, not comments originally posted in the dialects.
- No outside dialect test set exists yet; the outside tests are Standard Bangla only.
- The fusion weight (0.05) was chosen on the same folds that report the scores.
- BD-SHS labels hate speech, which is related to but not the same as bullying.

## Acknowledgements

BanglaBERT (csebuetnlp), scikit-learn, PyTorch, Hugging Face Transformers and Flask.
