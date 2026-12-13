# DoorDash Delivery Time Prediction

Predicting how many minutes a food delivery will take, from order, restaurant, courier and weather data. A regression project built with scikit-learn, using a Ridge regression pipeline that cuts the error of a naive baseline by more than half.

## Results

| Model | Validation MAE (min) | Notes |
|---|---|---|
| Predict the mean (baseline) | ~7.6 | Same 80/20 split |
| **Ridge (final)** | **3.44** | RMSE 6.81, R² 0.59 |

5-fold cross-validation on the training portion gives a Ridge MAE of 3.61 minutes (standard deviation 0.12 across folds), a little higher than the hold-out figure, so expect roughly 3.4 to 3.6 minutes on unseen data.

Ridge was chosen for its simplicity and interpretability: its coefficients show the direction and size of every effect.

## Data

- `deliveries_train.csv`: 8,000 labeled orders (March to August 2025)
- `deliveries_test.csv`: 2,000 orders without the target
- Target: `delivery_minutes`
- Features: order time, cuisine, restaurant average prep time, city zone, distance, item count, order subtotal, courier vehicle, courier trips completed, weather

Train and test cover the same dates, so a random split and ordinary k-fold CV are appropriate.

## Approach

1. **Cleaning**
   - `weather` (2.9% missing) is filled with an `"unknown"` category.
   - `courier_trips_completed` (4.1% missing) is clipped at the 99.5th percentile (the maximum was 45,151 against a median of 147), log-transformed, then mean-imputed on the log scale.
2. **Time features:** day of week, month, and a time-of-day period (morning, lunch, afternoon, dinner, late), based on the hourly pattern of delivery times.
3. **Dropped columns**
   - `order_id`: an identifier.
   - `restaurant_id`: its information is largely covered by prep time, zone and cuisine.
   - `order_subtotal`: correlated 0.91 with `items_count`.
4. **Encoding and scaling:** one-hot encoding for categoricals, standardization for numerics, all inside a `ColumnTransformer` and `Pipeline`, so every statistic is learned from training data only.
5. **Validation:** 80/20 hold-out split, then 5-fold CV for model comparison. The final model is refit on all 8,000 rows to predict the test file.

## Findings

- **Distance and restaurant prep time dominate.** In permutation importance, shuffling `distance_km` raises MAE by about 4.8 minutes and `restaurant_avg_prep_minutes` by about 3.3. Courier vehicle, time-of-day period, item count and weather follow far behind (0.3 to 0.8 minutes). Day of week and courier experience add very little.
- **A small tail of extreme deliveries cannot be predicted.** About 0.65% of orders take over 70 minutes (up to 139). They look like ordinary orders in every feature (distance, weather, vehicle, restaurant, date), so no available feature explains them. In the validation set, 10 such rows account for roughly two thirds of the total squared error. For that reason, MAE is the primary metric. RMSE and R² are dominated by these rows.

## Test predictions

`predictions.csv` contains a predicted `delivery_minutes` for each of the 2,000 test orders. The prediction median (31.2) matches the training target median (31). The predictions are less spread out than real delivery times (standard deviation 8.4 against 11.1), which is expected from a model with R² of about 0.59 that cannot foresee the extreme delays.

## Project structure

```
├── README.md
├── requirements.txt
├── Main.ipynb            # analysis, modeling and test predictions
├── deliveries_train.csv
├── deliveries_test.csv
└── predictions.csv
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Main.ipynb
```

Run the notebook from top to bottom. The last cells refit the model on all training data and write `predictions.csv`.

## Limitations and next steps

- Restaurant-level effects were not modeled beyond average prep time. Testing a target-encoded restaurant feature is a natural next step.
- Only a single random split and 5-fold CV were used, so differences below about 0.1 minutes between model variants are within noise.
- The model uses no information about the delivery itself (courier wait time, reassignments, live traffic), which is what would be needed to predict the extreme delays.
- Possible additions: hand-built distance and weather interactions, a robust loss or a tree-based model to reduce the pull of extreme deliveries, and a small API to serve predictions.

## Tech

Python, pandas, NumPy, scikit-learn, seaborn, matplotlib
