# Amazon Review Sentiment Analysis (ECMM445 Coursework)

This repository contains my project for the ECMM445 Data Science module at the University of Exeter.  
The project investigates how TF-IDF, topic modelling (LDA), and dimensionality-reduction techniques influence supervised sentiment-classification performance on Amazon review data.

---

## 📄 Full Report  
You can read the full coursework report here:

➡️ **[ECMM445_Bello_750094063_Report.pdf](report/ECMM445_Bello_750094063_Report.pdf)**

---

## 🎬 Video Presentation  
A short recorded overview of the project:

➡️ **[Watch Presentation Video](presentation/presentation.mp4)**

---

## 🧠 Project Overview

### **Research Question**
> *To what extent can TF-IDF and topic modelling be combined with supervised classifiers to predict review sentiment, and how do dimensionality-reduction strategies affect model performance?*

### **Key Themes**
- Feature extraction  
- Supervised vs. unsupervised ML  
- Curse of dimensionality  
- Accuracy vs interpretability  
- Computational constraints in high-dimensional NLP tasks  

---

## 🗂 Repository Contents

AMAZON-SENTIMENT-ANALYSIS/
│
├── presentation/
│ └── presentation.mp4
│
├── report/
│ └── ECMM445_Bello_750094063_Report.pdf
│
├── src/
│ └── preparationofdataset.ipynb
│
└── README.md

yaml
Copy code

---

## 🧪 Code  
The full data preparation and modelling workflow is available here:

➡️ **[Open the Jupyter Notebook](src/preparationofdataset.ipynb)**

---

## 🔍 Methods Summary

### **Dataset**
- 20,000 balanced Amazon reviews (positive/negative)
- Preprocessing: lowercasing, regex cleaning, stopword removal, lemmatisation, duplicate filtering

### **Feature Engineering**
- TF-IDF (5,000 features, uni + bigrams)  
- LDA topic modelling (5 topics)  
- PCA (2 components)  

### **Models Evaluated**
- Logistic Regression  
- Linear SVM  
- MLP Neural Network  

### **Evaluation Metrics**
- Accuracy  
- F1 Score  
- ROC curves  
- Confusion matrices  

---

## 📊 Key Results

| Model | Accuracy | F1 Score |
|-------|----------|----------|
| **Logistic Regression** | **0.832** | **0.833** |
| Linear SVM | 0.817 | 0.817 |
| MLP Neural Net | 0.811 | 0.812 |

**Highlights**
- Logistic Regression performed best on sparse TF-IDF features  
- PCA reduced information relevant for sentiment  
- LDA produced coherent themes but not sentiment-aligned  

---

## 📝 Author  
**Oluwaseyi Bello**  
MSc Human-Centred Artificial Intelligence (with Data Science)  
University of Exeter  
2025