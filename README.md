

## Overview

This project explores **Explainable Artificial Intelligence (XAI)** techniques for fake news detection using the **LIAR dataset**. The study compares traditional machine learning, deep learning, and transformer-based approaches while examining how model decisions can be interpreted using **LIME** and **SHAP**.

The goal is not only to achieve strong classification performance but also to provide transparency into why predictions are made.

---

## Models Implemented

### 1. Logistic Regression + TF-IDF

* TF-IDF feature extraction with unigram and bigram representations
* Logistic Regression classifier
* Serves as a strong and interpretable baseline

### 2. Bidirectional LSTM (BiLSTM)

* Pretrained GloVe word embeddings
* Bidirectional LSTM architecture
* Captures contextual information from sequential text

### 3. BERT Fine-Tuning

* Fine-tuned `bert-base-uncased`
* Transformer-based language understanding
* Used as the primary deep contextual model

---

## Explainability Methods

### LIME (Local Interpretable Model-Agnostic Explanations)

* Generates local explanations for individual predictions
* Identifies words that positively or negatively influence model outputs

### SHAP (SHapley Additive exPlanations)

* Measures feature contributions using game-theoretic principles
* Provides both local and global interpretability
* Enables comparison of important features across models

---

## Dataset

The project uses the **LIAR dataset**, a benchmark dataset for fake news and political fact-checking research.

The original multi-class labels are collapsed into a binary classification task:

* **Real**
* **Fake**

Dataset source:
https://www.cs.ucsb.edu/~william/data/liar_dataset.zip

---

## Evaluation Metrics

Models are evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

Additional analysis includes:

* Model comparison tables
* Prediction visualizations
* LIME explanations
* SHAP explanations
* Agreement analysis between LIME and SHAP feature rankings

---

## Project Workflow

1. Load and preprocess the LIAR dataset
2. Convert labels to binary classes
3. Train Logistic Regression baseline
4. Train BiLSTM with GloVe embeddings
5. Fine-tune BERT
6. Evaluate model performance
7. Generate confusion matrices
8. Apply LIME explanations
9. Apply SHAP explanations
10. Compare explanation consistency across models

---

## Technologies Used

* Python
* PyTorch
* Transformers (Hugging Face)
* Scikit-learn
* Pandas
* NumPy
* Matplotlib
* LIME
* SHAP

---

## Installation

```bash
pip install transformers datasets lime shap accelerate
pip install torch scikit-learn pandas numpy matplotlib
```

---

## Running the Notebook

Open the notebook and run all cells sequentially:

```bash
jupyter notebook Explainable_AI.ipynb
```

or

```bash
jupyter lab
```

---

## Key Research Questions

* How do traditional and deep learning models compare on fake news detection?
* Does BERT outperform classical machine learning approaches?
* Which words contribute most to fake and real news predictions?
* Do LIME and SHAP identify similar influential features?
* How can explainability improve trust in fake news detection systems?

---

## Repository Structure

```text
├── Explainable_AI.ipynb
├── README.md
└── results/
    ├── confusion_matrices
    ├── lime_explanations
    └── shap_explanations
```

---

## Future Improvements

* Add RoBERTa and DeBERTa benchmarks
* Perform cross-dataset evaluation
* Create an interactive explanation dashboard
* Extend to multiclass fact-checking labels
* Deploy as a web application

---

## License

This project is intended for educational and research purposes.
