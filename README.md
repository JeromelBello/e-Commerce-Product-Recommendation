# eCommerce Product Recommendation with a Scoring Model

A machine learning model that predicts a recommendation score from 0 to 1 for each product, so that products can be ranked for customers. Capstone project by Jeromel Bello.

## Problem

eCommerce retailers offer many brands and categories. The challenge is showing customers the products that are relevant to them. This is a **supervised regression** problem: the target is a continuous score, which keeps the information needed for ranking.

## Dataset

- Source: [Kaggle eCommerce product recommendation dataset](https://www.kaggle.com/datasets/kartikeybartwal/ecomerce-product-recommendation-dataset)
- 1,474 rows, 12 features and 1 target
- 456 exact duplicates removed, leaving 1,018 unique rows

If the CSV is not in `data/`, download it from the link above and save it as `data/content_based_recommendation_dataset.csv`.

## Results

Measured on 204 test records:

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 0.080 | 0.110 | 0.870 |
| Decision Tree | 0.065 | 0.102 | 0.887 |
| **Random Forest (selected)** | **0.045** | **0.073** | **0.943** |

Counting a score of 0.5 or higher as "recommend", the Random Forest found 141 of 151 relevant products (recall 93.4%), and 141 of its 144 recommendations were relevant (precision 97.9%).

Review sentiment is the most important feature, followed by product rating.

## Fairness and limitations

- Disparate impact is below the 0.80 guideline for female (0.71), plains (0.77) and coastal (0.66) customers. These gaps should be reduced and re-audited before any real use.
- There are no customer or product IDs, so results cannot be measured per customer.
- The dataset is small, and some prices look unrealistic, so it may be partly synthetic.
- These are offline results. They do not show an effect on sales.

## Project structure

```
├── data/            Dataset (CSV)
├── models/          Saved model and its settings
├── notebooks/       Full analysis, from EDA to the fairness audit
├── presentations/   Technical and business slide decks
├── reports/         Final report
├── src/
│   ├── preprocess.py   Cleaning, feature engineering and feature selection
│   └── train.py        Trains and compares three models, saves the best
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/JeromelBello/e-Commerce-Product-Recommendation.git
cd e-Commerce-Product-Recommendation
pip install -r requirements.txt
python src/train.py
```

To see the full analysis, open the notebook in `notebooks/` and choose **Restart & Run All**.

Results may differ slightly with other library versions.
