# Predicting Term Deposit Subscriptions from Bank Marketing Data

Group project for **Introduction to Machine Learning** at Kazakh-British Technical University (KBTU), Team 44.

A Portuguese bank calls its customers to offer a term deposit. Every call costs time and money, and most customers say "no".
We built a binary classification model that predicts whether a customer will subscribe, so the bank can call the most promising customers first.

## Live app

**[Open the app](https://44-bank-marketing-ml.streamlit.app)** — enter a customer's details and click **Predict**.

The app (`app.py`) is built with Streamlit and loads the saved model `model.joblib`; it does not retrain the model.

## Team

| Member | Role |
|---|---|
| Azamatkyzy Aidana | EDA Lead |
| Orazaly Kassymbek | Modelling Lead |
| Salimgerey Yedige | Report and Presentation Lead |

## Dataset

[Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) from the UCI Machine Learning Repository
(file `bank-full.csv`): 45,211 customers, 16 input features and the target `y`.

- **Target:** `y` — did the customer subscribe to a term deposit? (yes = 1, no = 0)
- **Class balance:** 88.3% "no", 11.7% "yes"

## Hypothesis

> Customers with a higher average yearly account balance and no housing or personal loans are more likely to subscribe to a bank term deposit than customers with lower balances or existing loans.

**Result: partly supported.** Customers without a housing loan subscribed more often (16.7% vs 7.7%), and so did customers without a personal loan (12.7% vs 6.7%).
But balance alone is only weakly related to the target (correlation 0.05). The strongest signal is the result of the previous marketing campaign.

## Method

1. **Cleaning:** removed 288 rows with `job = unknown`; kept other "unknown" values as their own category; dropped `duration` because it is known only after the call (data leakage); added `previously_contacted` from `pdays`.
2. **Encoding:** binary columns mapped to 0/1; `job`, `marital`, `education`, `contact`, `month`, `poutcome` one-hot encoded (`drop_first=True`). Final data: 44,923 rows, 41 features.
3. **Split:** 80% train / 20% test, `stratify=y`, `random_state=42`.
4. **Outliers and scaling:** IQR capping of `balance` and `campaign` and `StandardScaler`, both fitted on the training set only.
5. **Models:** Logistic Regression (baseline), K-Nearest Neighbors (k = 5), Decision Tree (max_depth = 5).
6. **Evaluation:** precision, recall and F1 for the "yes" class, plus 5-fold cross-validation F1 on the training set. The best model was chosen in advance by mean CV F1.

## Results

| Model | Accuracy | Precision | Recall | F1 (test) | CV F1 (mean ± std) |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.8932 | 0.6522 | 0.1855 | 0.2889 | **0.2791 ± 0.0227** |
| KNN (k = 5) | 0.8871 | 0.5471 | 0.2046 | 0.2978 | 0.2745 ± 0.0190 |
| Decision Tree (max_depth = 5) | 0.8922 | 0.6178 | 0.2046 | 0.3074 | 0.2617 ± 0.0208 |

**Logistic Regression** has the best cross-validation F1. The Decision Tree is slightly better on the single test split, but the differences are smaller than the variation between folds, so no model is clearly better.

In plain language: out of every 100 customers who really subscribe, the model finds about 19, and it raises about 1 false alarm per 100 customers who say "no". When it predicts "yes", it is right 65% of the time, compared with 11.7% for a random call.

**Main error:** the model misses most subscribers (856 of 1,051 in the test set). It relies on past campaign success: among customers without a successful previous campaign, 9.72% really subscribed, but the model predicted "yes" for only 0.70%.

![Correlation heatmap](figures/correlation_heatmap.png)

## Repository structure

```
├── app.py                             # Streamlit app
├── model.joblib                       # saved final model (Logistic Regression pipeline)
├── features.py                        # preprocessing steps used by the saved model
├── train_model.py                     # trains the final model and saves model.joblib
├── data/
│   └── bank-full.csv                  # UCI Bank Marketing dataset
├── notebooks/
│   └── week2_eda_preprocessing.ipynb  # EDA and preprocessing (Week 2)
├── src/
│   └── reproduce_week3.py             # reruns the Week 3 models and prints the results
├── reports/
│   ├── week1_proposal.docx            # project proposal
│   ├── week3_modelling.pdf            # Week 3 modelling notebook (exported)
│   └── week4_final_report.pdf         # final report
├── presentation/
│   ├── week4_slides.pptx
│   └── week4_slides.pdf
├── figures/                           # plots from the Week 2 notebook
├── requirements.txt                   # packages for the app (used by Streamlit Cloud)
├── requirements-dev.txt               # extra packages for the notebook
└── README.md
```

## How to run

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt

# run the app locally (opens http://localhost:8501)
streamlit run app.py

# retrain the final model and save model.joblib (optional)
python train_model.py

# rerun all three Week 3 models and print the comparison table
python src/reproduce_week3.py
```

To open the EDA notebook, also run `pip install -r requirements-dev.txt`, then `jupyter notebook notebooks/week2_eda_preprocessing.ipynb`.

`src/reproduce_week3.py` follows the same steps as the Week 3 notebook and prints the same metrics as the table above.
`train_model.py` saves the final Logistic Regression together with all preprocessing steps as one scikit-learn `Pipeline`,
so the app can pass raw inputs to it. It gives the same test results (F1 0.2889); because the preprocessing is refitted
inside every fold, its 5-fold CV F1 is 0.2778 ± 0.0220.

## Limitations and next steps

- All models use the default decision threshold of 0.5, which is not ideal when only 11.7% of customers say "yes". Next, we would try `class_weight="balanced"` or a lower threshold chosen with cross-validation.
- IQR capping and scaling were fitted before cross-validation; a scikit-learn `Pipeline` would refit them inside every fold.
- About 82% of customers had no previous campaign, and for them the model has very little information.

## References

- Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306 (CC BY 4.0)
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
