# Amazon Review Sentiment Analysis

A supervised sentiment classifier for Amazon product reviews, built for the ECMM445 Data Science module at the University of Exeter. Feed it a review, get back positive or negative, backed by an evaluated, compared, and visualised pipeline, not a single black-box number.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data-150458?style=flat&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Arrays-013243?style=flat&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-NLP-3776AB?style=flat)
![gensim](https://img.shields.io/badge/gensim-Topic%20Modelling-0B5D22?style=flat)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Seaborn-11557C?style=flat)

---

## Deliverables

| | Link |
|---|---|
| **Full report** | [ECMM445_Bello_750094063_Report.pdf](report/ECMM445_Bello_750094063_Report.pdf) |
| **Presentation video** | [presentation.mp4](presentation/presentation.mp4) |
| **Notebook (code)** | [preparationofdataset.ipynb](src/preparationofdataset.ipynb) |
| **Architecture diagram** | [sentiment-pipeline.drawio](architecture/sentiment-pipeline.drawio) |

---

## The brief

A business getting thousands of product reviews a day can't read every one by hand, so a system that reads them first and flags the negative ones needs to exist somewhere between "customer writes a review" and "someone on the team notices there's a problem." This project builds that first step: an end-to-end pipeline that ingests raw reviews, cleans them, turns them into features a model can use, and trains three different classifiers to see which approach actually works, not just which one sounds more sophisticated.

It was built to answer one specific research question: *to what extent can TF-IDF and topic modelling be combined with supervised classifiers to predict review sentiment, and how do dimensionality-reduction strategies affect performance?* The answer is below, backed by numbers, not intuition.

---

## What it does

```python
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(max_iter=200)
lr.fit(X_train_tfidf, y_train)
y_pred_lr = lr.predict(X_test_tfidf)
```

```
Logistic Regression   accuracy 0.832   F1 0.833
Linear SVM             accuracy 0.818   F1 0.817
MLP Neural Net          accuracy 0.812   F1 0.812
```

Every one of those numbers is measured on a held-out test set the model never saw during training, 4,000 reviews out of 20,000, so it reflects generalisation, not memorisation.

---

## Results

| Model | Accuracy | F1 Score |
|---|---|---|
| **Logistic Regression** | **83.2%** | **0.833** |
| Linear SVM | 81.8% | 0.817 |
| MLP Neural Net | 81.2% | 0.812 |

All three numbers come from the same held-out test set, using the same TF-IDF features, so the comparison isolates the model, not the data.

- Logistic Regression won, despite being the simplest of the three. On sparse, linear-friendly TF-IDF features, extra model complexity didn't buy extra accuracy.
- PCA, compressing 5,000 features down to 2 dimensions, lost information the classifiers actually needed. It stayed a visualisation tool, not a preprocessing step.
- LDA found five coherent topics, books, music, general products, electronics and customer service, guides and games, but those topics tracked what a review was about, not whether it was positive.

---

## How it works

```
train.csv + test.csv (label, title, review)
              |
              v
       Merge + relabel
   (1 -> negative, 2 -> positive)
              |
              v
       Balanced sample
 10,000 positive + 10,000 negative
 (sampled BEFORE cleaning, for speed)
              |
              v
         Text cleaning
 lowercase -> strip punctuation/numbers
 -> remove stopwords -> lemmatise
 -> drop short rows -> drop duplicates
              |
              v
    Stratified 80 / 20 split
              |
      +-------+-------+
      |               |
      v               v
 Train (16,000)   Test (4,000, held out)
      |               |
      +-------+-------+
              |
              v
        TF-IDF vectoriser
 5,000 features, unigrams + bigrams, min_df=5
              |
      +-------+-------------------+
      |                           |
      v                           v
 Logistic Regression /      PCA (2D) + LDA (5 topics)
 Linear SVM / MLP            exploratory only, never
      |                       fed into a classifier
      v
 Evaluate on the held-out test set
  accuracy, F1, confusion matrix, ROC/AUC
              |
              v
    Results table + visual reporting
```

### Why three models on identical features

This is the decision worth defending hardest, so it's worth explaining properly.

Logistic Regression, Linear SVM, and an MLP all trained on the exact same TF-IDF matrix, on purpose. If only one model had been tried, "83% accuracy" would say nothing about whether that number came from a good modelling choice or just from the features doing all the work. Running three side by side turns the model choice itself into something measured rather than assumed, and it's what actually revealed the more interesting result: the simplest model won. That's a stronger answer to "why these three models" than picking whichever one scored highest and only showing that one.

### Why PCA and LDA never touch the models

The TF-IDF matrix is 5,000 dimensions and mostly zeros. Two different techniques were used to make sense of that, for two different reasons. PCA compressed it down to 2 dimensions purely to plot it and see whether positive and negative reviews separated visually, they didn't cleanly, which is itself useful information about how hard this problem is. LDA grouped the vocabulary into 5 topics to check whether "what a review is about" lines up with "whether it's positive", it doesn't. Neither technique fed its output back into the classifiers, because neither one turned out to help the actual task. Keeping them as a labelled side branch, rather than quietly wiring them into the pipeline, is what makes that finding visible instead of hidden.

---

## Tech stack

### Data & modelling
| Technology | Purpose |
|---|---|
| [pandas](https://pandas.pydata.org/) | loading, merging, sampling the review data |
| [NumPy](https://numpy.org/) | array operations underneath the pipeline |
| [scikit-learn](https://scikit-learn.org/) | TF-IDF, PCA, LDA, all three classifiers, evaluation metrics |

### NLP
| Technology | Purpose |
|---|---|
| [NLTK](https://www.nltk.org/) | stopword removal, WordNet lemmatisation |
| [gensim](https://radimrehurek.com/gensim/) / [pyLDAvis](https://github.com/bmabey/pyLDAvis) | installed for topic-model exploration and visualisation |

### Visualisation
| Technology | Purpose |
|---|---|
| [Matplotlib](https://matplotlib.org/) | PCA scatter plot, ROC curves |
| [Seaborn](https://seaborn.pydata.org/) | confusion matrix heatmaps |

### Environment
| Technology | Purpose |
|---|---|
| Jupyter Notebook | the whole pipeline lives in one notebook, cell by cell |
| Anaconda | package management |

---

## Architecture

Everything in this project runs inside one Jupyter notebook, executed top to bottom, cell by cell. There's no API, no service boundary, no deployment, this is a coursework pipeline meant to be read and reproduced, not one meant to sit behind a URL.

```
src/preparationofdataset.ipynb
      |
      |-- Load, merge, relabel, balance, clean, split
      |-- TF-IDF -> train Logistic Regression, SVM, MLP
      |-- Evaluate: accuracy, F1, classification report
      |-- Visualise: PCA scatter, confusion matrices, ROC curves
      |-- LDA topic modelling, print topic words
      |-- Final accuracy / F1 comparison table
```

[`architecture/sentiment-pipeline.drawio`](architecture/sentiment-pipeline.drawio) lays the same flow out visually, open it in [diagrams.net](https://app.diagrams.net/) if you want to walk through the design without opening the notebook.

---

## Running locally

**Requirements:** Python 3.x, Jupyter, a copy of the Amazon Reviews Polarity dataset (`train.csv` / `test.csv` with columns `label`, `title`, `review`)

```bash
git clone <repo-url>
cd amazon-sentiment-analysis

python -m venv .venv
.venv\Scripts\pip install pandas numpy scikit-learn nltk matplotlib seaborn gensim pyLDAvis jupyter
```

Update the two file paths near the top of the notebook to point at your own `train.csv` and `test.csv`, then:

```bash
.venv\Scripts\jupyter notebook src/preparationofdataset.ipynb
```

Run all cells top to bottom. NLTK downloads `stopwords` and `wordnet` automatically on first run.

---

## Dataset

The raw `train.csv` / `test.csv` aren't included in this repo, standard practice for a dataset that size. Point the notebook at your own copy of the Amazon Reviews Polarity dataset to reproduce the results.

Sampling happens **before** cleaning, not after, so the expensive lemmatisation step only ever runs on the 20,000 reviews actually used, not the full multi-million row dataset. The sample is balanced by construction, 10,000 positive and 10,000 negative, so a model can't score well just by guessing the majority class. After cleaning, rows under three characters and exact duplicate reviews are dropped, and the split is stratified so both the 16,000-review training set and the 4,000-review test set keep that same balance. `random_state=42` throughout, so the split is reproducible, not a lucky draw.

---

## Project structure

```
amazon-sentiment-analysis/
├── src/
│   └── preparationofdataset.ipynb   full pipeline: load, clean, feature engineer, train, evaluate
├── report/
│   └── ECMM445_Bello_750094063_Report.pdf
├── presentation/
│   └── presentation.mp4
├── architecture/
│   └── sentiment-pipeline.drawio    editable pipeline diagram
└── README.md
```

---

## Roadmap

- [ ] Parameterise the dataset paths instead of the hardcoded local path currently in the notebook
- [ ] Swap TF-IDF for sentence embeddings or a small transformer, to see if 83% is a features ceiling or a model ceiling
- [ ] Wrap the trained model in a small `predict(text)` function so a single review can be scored without rerunning the whole notebook
- [ ] Move shared logic, cleaning and evaluation, out of notebook cells into importable functions, for reuse and testing

---

Built solo by **Oluwaseyi Bello**, MSc Human-Centred Artificial Intelligence (with Data Science), University of Exeter, for the ECMM445 Data Science module.
