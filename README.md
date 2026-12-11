# Medical Insurance Cost Prediction

A Multiple Linear Regression model that estimates individual medical insurance charges from demographic and health-related factors, and identifies the key drivers of medical costs for insurance underwriting.

## Objective

Build and evaluate a regression model that predicts individual medical charges, and use its coefficients to understand which factors influence costs the most.

## Dataset

- **Source:** [Kaggle: Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance)
- **Target variable:** `charges` (continuous; individual medical costs)

| Type | Features |
|---|---|
| Numerical | `age`, `bmi`, `children` |
| Categorical | `sex`, `smoker`, `region` |

## Methodology

### 1. Data Understanding and Preprocessing
- Checked all columns for missing or null values.
- Encoded categorical variables (`sex`, `smoker`, `region`) using one-hot encoding (`pd.get_dummies`) with `drop_first=True` to avoid the dummy variable trap (multicollinearity).
- Split the data into 80% training and 20% test sets using `train_test_split`.

### 2. Model Development
- Trained a Multiple Linear Regression model (`LinearRegression`) on `age`, `bmi`, `children`, and the encoded `sex`, `smoker`, and `region` columns.
- Generated predictions on the unseen test set.

### 3. Model Evaluation
- Evaluated with Mean Absolute Error (MAE), Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and the coefficient of determination (R²).
- Visualized performance with an actual vs. predicted charges scatter plot.

## Results

| Metric | Value |
|---|---|
| R² Score | ~0.783 |
| Mean Absolute Error (MAE) | ~$4,180 |
| Root Mean Squared Error (RMSE) | ~$5,790 |

## Key Findings

- The model explains about **78.3%** of the variance in medical charges on the test set.
- **Smoking status** is the strongest predictor of higher charges, followed by **age** and **BMI**.
- **Region** and **sex** have minimal impact compared with the core health metrics.
- The actual vs. predicted scatter plot shows distinct clusters, which points to non-linear patterns that a linear model cannot fully capture.

## Limitations

Linear regression sums the independent effects of each feature, so it cannot recognize interactions between them. For example, higher BMI appears to raise costs sharply almost only for smokers, but the model cannot capture this combined effect unless an interaction feature is created manually.

## Future Work

- Add an interaction feature such as `bmi × smoker`.
- Try non-linear models such as Random Forest or Gradient Boosting and compare them against this baseline.
- Use cross-validation for a more reliable performance estimate.

## Conclusion

The model identifies the main drivers of medical insurance costs. Smoking status has the largest effect on charges, ahead of age and BMI, both of which steadily increase expected costs. Demographic factors such as region and sex contribute little. The main limitation is the assumption of additive, independent linear effects, which prevents the model from capturing feature interactions.

## Tech Stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn

## How to Run

```bash
git clone <repository-url>
cd <repository-folder>
pip install pandas numpy scikit-learn matplotlib seaborn
jupyter notebook
```

Download the dataset from the Kaggle link above and place it in the project folder before running the notebook.
