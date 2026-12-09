# Regression on California Housing

Project completed for the **Diploma in Data Science, Machine Learning and its Applications** (2026 edition), *Introduction to Machine Learning* course, Lab 1.

We work with the **California Housing** dataset (California census, USA), with the goal of predicting the median house value per block group from socioeconomic and geographic attributes, exploring different regression models and comparing how well they generalize.

## Authors

Group 14:
- María José Kanagusuku
- Nicolás Uriel Mansutti
- Rafael Andrés Pignata
- María Valeria Sieyra

## Data source

[California Housing dataset](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset), included in `scikit-learn` (`sklearn.datasets.fetch_california_housing`). No manual download is needed.

## Methodology

1. **Exploratory analysis:** the relationship between each attribute and the target variable, a correlation matrix, and the identification of redundant attributes (`AveRooms`/`AveBedrms`) and correlated geographic variables (`Latitude`/`Longitude`).
2. **Simple linear regression**, using the attribute most correlated with the target (`MedInc`).
3. **Detecting and cleaning a dataset artifact:** the target is artificially truncated at 5.0 (the census caps the recorded value), which biases the fit. We identified ~1032 affected records and evaluated the impact of removing them.
4. **Polynomial regression** of different degrees on the same attribute, to study the bias/variance trade-off.
5. **Multivariable regression**, adding `Latitude` and `Longitude` to `MedInc`.

## Main findings

**The target is truncated at 5.0**, a census artifact rather than a real pattern in the data. Ignoring it biases any model:

![Target distribution and truncation](images/target_truncation.png)

Removing those ~1032 records improved the MSE on both sets by more than 20% (Train: 0.696 → 0.538; Test: 0.722 → 0.554) without opening a gap between train and test. In other words, the improvement didn't come from overfitting but from removing real noise.

**Correlation matrix** used to choose attributes:

![Correlation matrix](images/correlation_matrix.png)

`MedInc` (median income) is by far the most informative attribute (r=0.69). `Latitude`/`Longitude` are strongly anti-correlated with each other (r=-0.92), which reflects California's elongated geography.

**Polynomial regression:** the optimal degree turned out to be 7, although the improvement over the simple linear model is modest (test MSE: 0.554 → 0.545). From roughly degree 12 onwards, both the training and the test error start to grow, with the test error rising faster (at degree 15, train ≈ 0.62 and test ≈ 0.64).

![Error curves by polynomial degree](images/polynomial_error_curves.png)

**Multivariable regression:** adding `Latitude` and `Longitude` (2 more columns) lowered the error from ~0.55 to ~0.35. That's a much bigger improvement than raising the polynomial degree with a single attribute, which shows the value of adding relevant geographic information over increasing model complexity.

![Error curves by polynomial degree with MedInc, Latitude and Longitude](images/polynomial_error_curves_multivariable.png)

## Tools

`pandas`, `numpy`, `scikit-learn` (`LinearRegression`, `PolynomialFeatures`, `train_test_split`, `mean_squared_error`), `matplotlib`, `seaborn`.

## Repository structure

```
.
├── README.md
├── notebook.ipynb
├── requirements.txt
└── images/
    ├── correlation_matrix.png
    ├── target_truncation.png
    ├── polynomial_error_curves.png
    └── polynomial_error_curves_multivariable.png
```

## How to reproduce

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

The dataset is downloaded automatically through `scikit-learn`, so no local files are needed.
