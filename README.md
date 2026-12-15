[LIVE LINK](https://coutdg-churnpredicition-1-app-ofalvh.streamlit.app/)

# Customer Churn Prediction

This project predicts whether a customer will churn using five account features. I compared logistic regression, XGBoost, and an RBF support vector machine in [the notebook](notebook.ipynb). The Streamlit app uses the fitted XGBoost pipeline to score one customer at a time.

## Data and features

The [dataset](customer_churn_data.csv) contains 1,000 customers. Of those, 883 churned and 117 stayed. The target is `Churn`, encoded as `1` for customers who churned and `0` for customers who stayed.

| Feature | How it was prepared |
| --- | --- |
| `Age` | Used as a numeric feature. |
| `Gender` | Encoded `Female` as `1` and `Male` as `0`. |
| `Tenure` | Used the customer's tenure in months. |
| `MonthlyCharges` | Used the monthly charge as a numeric feature. |
| `InternetService` | One-hot encoded the service category and ignored unseen categories. The CSV's `None` values are loaded as missing by pandas, then filled with `Unknown` during training. The app presents this option as **No internet service**. |

Logistic regression and SVM standardize the four numeric inputs, including the encoded gender column. XGBoost passes those four inputs through at their original scale. Each model fits its own preprocessing pipeline on the training split.

## Model comparison

All three models used the same stratified 80/20 split with a random seed of 42. The test set contained 200 customers, of whom 177 churned and 23 stayed.

| Model | Accuracy | Balanced accuracy | ROC-AUC | Recall for stayed customers |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 87.0% | 49.2% | 0.828 | 0.0% |
| **XGBoost** | **88.0%** | **63.0%** | **0.917** | **30.4%** |
| RBF SVM | 88.5% | 50.0% | 0.885 | 0.0% |

I chose **XGBoost** because it had the highest ROC-AUC and balanced accuracy. The RBF SVM reached 88.5% accuracy by predicting churn for every test customer at its default decision boundary. Balanced accuracy averages recall across both classes, which makes that failure visible. XGBoost correctly identified 7 of the 23 customers who stayed, leaving room to improve minority-class recall.

## Run the Streamlit app

With Python 3.11, open a terminal in the project folder and run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501), enter the five customer details, and click **Predict churn**. The app displays the estimated probabilities of churn and staying and the predicted class at the default 50% cutoff.

[The app](app.py) loads [xgb_churn_pipeline.pkl](xgb_churn_pipeline.pkl), which contains the fitted preprocessing and XGBoost classifier. The app uses the saved pipeline for inference.
