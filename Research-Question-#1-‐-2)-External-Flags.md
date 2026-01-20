# Phase 2

## When using the external features (Match day & Holiday)

<img width="1028" height="360" alt="horizon_comparison" src="https://github.com/user-attachments/assets/56a1f3d5-bd10-42b9-bd9d-3863dd75817c" />

<br>

**30 min horizon:**
- Base:
   - MAE = 38.48
   - R² = 0.664

- Extended (match_day + holiday):
   - MAE = 36.82
   - R² = 0.683

• Improvements:

- MAE decreased by 1.66p, corresponding to approximately a 4.3% reduction in error.
- R² improved from 0.664 to 0.683, an increase of 0.019 (about a 3% relative improvement).

→ **“In the short-term horizon (30 minutes), external factors reduce prediction error by roughly 4%.”**

<br>

**1 hour horizon:**
- Base: MAE 55.20, R² 0.133
- Extended: MAE 53.81, R² 0.200

• Improvements:

- MAE decreased by 1.39p, corresponding to approximately a 2.5% reduction in error.
- R² increased from 0.133 to 0.200, which represents a relatively substantial improvement.

→ **“For the 1‑hour horizon, holiday and game‑day information raises the R² from 0.13 to 0.20.”**

<br>

**Long-term (3 hour / next_day):**
- There's little difference between 'base' and 'extended'

→ “For the long‑term horizons (3 hours and next day), prediction remains highly challenging, and the current set of external variables provides virtually no improvement over the base model.”

<br>

It means,

``` text
For 30-minute forecasts, adding external calendar-based factors (match day and public holiday flags) reduced MAE by 4.3% (38.48 → 36.82) and increased R² from 0.66 to 0.68. 
For the 1-hour horizon, MAE decreased by 2.5% (55.20 → 53.81) and R² improved from 0.13 to 0.20, 
indicating a noticeable gain in explained variance for short-term forecasts. 
In contrast, for 3-hour and next-day horizons, the benefit of these simple external factors was negligible, 
and overall performance remained weak.
```

``` text
Short‑term (30 min, 1 hour)
• 	The model can make reasonably accurate predictions using internal features alone.
• 	Adding match_day and is_holiday yields small but consistent improvements.
Medium / Long‑term (3 hours, next day)
• 	Internal features plus current calendar variables explain very little of the variance.
• 	This provides evidence that stronger external factors (e.g., weather, major events) are needed to improve long‑horizon predictions.
```

<br>

In Feature importance,

**Top 3 of 30min extended:**

- occ_pct: 0.88
- is_holiday: 0.11
- is_match_day: 0.005


**Top 3 of 1h extended:**

- occ_pct: 0.87
- is_holiday: 0.05
- is_match_day: 0.035


***


### 2. Feature Engineering (Make Target)

   `python -m src.feature_engineer`


**Result**

``` bash
======================================================================
FEATURE ENGINEERING FOR RQ1 (Stop-based)
======================================================================
Loading processed data...
  ✓ RE5: 64,195 rows
  ✓ RE6: 129,967 rows

Adding holiday flag...
  ✓ Years covered: [np.int32(2022), np.int32(2023), np.int32(2024)]
  ✓ Holiday examples: [(datetime.date(2022, 1, 1), 'Neujahr'), (datetime.date(2022, 4, 15), 'Karfreitag'), (datetime.date(2022, 4, 17), 'Ostersonntag'), (datetime.date(2022, 4, 18), 'Ostermontag'), (datetime.date(2022, 5, 1), 'Erster Mai')]
  ✓ is_holiday=True count: 2,250

Creating stop-based horizon targets...
  Approach: Each stop's train sequence (dep_id + trip_dep_time)
  Processing 30min (1 trains ahead)...
  Processing 1h (2 trains ahead)...
  Processing 3h (6 trains ahead)...
  Processing next_day (48 trains ahead)...

  ✓ Original rows: 64,195
  ✓ Rows with valid targets: 64,149
  ✓ Dropped: 46

✓ Saved: data/processed/re5_with_targets.csv

Sample (first stop's train sequence):
      dep_id       trip_dep_time  occ_pct  occ_30min_ahead  occ_1h_ahead
0  900003200 2022-02-22 20:22:00     5.00             8.54          2.14
1  900003200 2022-02-24 20:22:00     8.54             2.14          9.52
2  900003200 2022-03-01 20:22:00     2.14             9.52         14.05
3  900003200 2022-03-01 20:22:00     9.52            14.05          5.36
4  900003200 2022-03-01 20:22:00    14.05             5.36         11.13
5  900003200 2022-03-01 20:22:00     5.36            11.13          6.43
6  900003200 2022-03-01 20:22:00    11.13             6.43          0.00
7  900003200 2022-03-01 20:22:00     6.43             0.00          5.21
8  900003200 2022-03-04 20:22:00     0.00             5.21          0.00
9  900003200 2022-03-05 20:22:00     5.21             0.00          4.79

======================================================================
✅ FEATURE ENGINEERING COMPLETED
======================================================================

```

<br>


### 3. Model training (RandomForest 4 horizons training)

   `python -m src.model_trainer --features both`

``` bash
======================================================================
RQ1 MODEL TRAINING
======================================================================
======================================================================
TRAINING: 30min horizon | base features
======================================================================

Prepared data for 30min (base):
  Features: ['hour', 'dow', 'is_rush_hour', 'is_weekend', 'is_night', 'is_match_day', 'occ_pct']
  Target: occ_30min_ahead
  Samples: 64,149

  Train samples: 51,319
  Test samples:  12,830

  Training RandomForest (100 trees)...
  ✓ Training completed

  Evaluation Results:
    MAE:  38.482
    RMSE: 319.139
    R²:   0.664

  Top 3 Important Features:
    occ_pct: 0.9878
    is_match_day: 0.0090
    dow: 0.0027

  ✓ Model saved: outputs\rq1_models\rf_30min_base.joblib
======================================================================
TRAINING: 30min horizon | extended features
======================================================================
  df = pd.read_csv(data_path, parse_dates=['trip_start_date', 'trip_dep_time', 'trip_arr_time'])
  df = pd.read_csv(data_path, parse_dates=['trip_start_date', 'trip_dep_time', 'trip_arr_time'])

Prepared data for 30min (extended):
  Features: ['hour', 'dow', 'is_rush_hour', 'is_weekend', 'is_night', 'is_match_day', 'occ_pct', 'is_match_day', 'is_holiday']
  Target: occ_30min_ahead
  Samples: 64,149

  Train samples: 51,319
  Test samples:  12,830

  Training RandomForest (100 trees)...
  ✓ Training completed

  Evaluation Results:
    MAE:  36.818
    RMSE: 310.118
    R²:   0.683

  Top 3 Important Features:
    occ_pct: 0.8829
    is_holiday: 0.1056
    is_match_day: 0.0047

  ✓ Model saved: outputs\rq1_models\rf_30min_extended.joblib
======================================================================
TRAINING: 1h horizon | base features
======================================================================
  df = pd.read_csv(data_path, parse_dates=['trip_start_date', 'trip_dep_time', 'trip_arr_time'])
  df = pd.read_csv(data_path, parse_dates=['trip_start_date', 'trip_dep_time', 'trip_arr_time'])

Prepared data for 1h (base):
  Features: ['hour', 'dow', 'is_rush_hour', 'is_weekend', 'is_night', 'is_match_day', 'occ_pct']
  Target: occ_1h_ahead
  Samples: 64,103

  Train samples: 51,282
  Test samples:  12,821

  Training RandomForest (100 trees)...
  ✓ Training completed

  Evaluation Results:
    MAE:  55.201
    RMSE: 444.966
    R²:   0.133

  Top 3 Important Features:
    occ_pct: 0.9573
    is_match_day: 0.0269
    dow: 0.0100

  ✓ Model saved: outputs\rq1_models\rf_1h_base.joblib
======================================================================
TRAINING: 1h horizon | extended features
======================================================================
  df = pd.read_csv(data_path, parse_dates=['trip_start_date', 'trip_dep_time', 'trip_arr_time'])
  df = pd.read_csv(data_path, parse_dates=['trip_start_date', 'trip_dep_time', 'trip_arr_time'])

Prepared data for 1h (extended):
  Features: ['hour', 'dow', 'is_rush_hour', 'is_weekend', 'is_night', 'is_match_day', 'occ_pct', 'is_match_day', 'is_holiday']
  Target: occ_1h_ahead
  Samples: 64,103

  Train samples: 51,282
  Test samples:  12,821

  Training RandomForest (100 trees)...
  ✓ Training completed

  Evaluation Results:
    MAE:  53.814
    RMSE: 427.467
    R²:   0.200

  Top 3 Important Features:
    occ_pct: 0.8681
    is_holiday: 0.0515
    is_match_day: 0.0348

  ✓ Model saved: outputs\rq1_models\rf_1h_extended.joblib
======================================================================
TRAINING: 3h horizon | base features
======================================================================
  df = pd.read_csv(data_path, parse_dates=['trip_start_date', 'trip_dep_time', 'trip_arr_time'])
  df = pd.read_csv(data_path, parse_dates=['trip_start_date', 'trip_dep_time', 'trip_arr_time'])

Prepared data for 3h (base):
  Features: ['hour', 'dow', 'is_rush_hour', 'is_weekend', 'is_night', 'is_match_day', 'occ_pct']
  Target: occ_3h_ahead
  Samples: 63,919

  Train samples: 51,135
  Test samples:  12,784

  Training RandomForest (100 trees)...
  ✓ Training completed

  Evaluation Results:
    MAE:  72.733
    RMSE: 603.380
    R²:   0.032

  Top 3 Important Features:
    occ_pct: 0.9179
    dow: 0.0664
    is_weekend: 0.0092

  ✓ Model saved: outputs\rq1_models\rf_3h_base.joblib
======================================================================
TRAINING: 3h horizon | extended features
======================================================================
  df = pd.read_csv(data_path, parse_dates=['trip_start_date', 'trip_dep_time', 'trip_arr_time'])
  df = pd.read_csv(data_path, parse_dates=['trip_start_date', 'trip_dep_time', 'trip_arr_time'])

Prepared data for 3h (extended):
  Features: ['hour', 'dow', 'is_rush_hour', 'is_weekend', 'is_night', 'is_match_day', 'occ_pct', 'is_match_day', 'is_holiday']
  Target: occ_3h_ahead
  Samples: 63,919

  Train samples: 51,135
  Test samples:  12,784

  Training RandomForest (100 trees)...
  ✓ Training completed

  Evaluation Results:
    MAE:  72.735
    RMSE: 603.374
    R²:   0.032

  Top 3 Important Features:
    occ_pct: 0.9174
    dow: 0.0677
    is_weekend: 0.0078

  ✓ Model saved: outputs\rq1_models\rf_3h_extended.joblib
======================================================================
TRAINING: next_day horizon | base features
======================================================================
  df = pd.read_csv(data_path, parse_dates=['trip_start_date', 'trip_dep_time', 'trip_arr_time'])
  df = pd.read_csv(data_path, parse_dates=['trip_start_date', 'trip_dep_time', 'trip_arr_time'])

Prepared data for next_day (base):
  Features: ['hour', 'dow', 'is_rush_hour', 'is_weekend', 'is_night', 'is_match_day', 'occ_pct']
  Target: occ_next_day_ahead
  Samples: 62,124

  Train samples: 49,699
  Test samples:  12,425

  Training RandomForest (100 trees)...
  ✓ Training completed

  Evaluation Results:
    MAE:  75.732
    RMSE: 575.876
    R²:   -0.022

  Top 3 Important Features:
    occ_pct: 0.8898
    dow: 0.0984
    is_match_day: 0.0104

  ✓ Model saved: outputs\rq1_models\rf_next_day_base.joblib
======================================================================
TRAINING: next_day horizon | extended features
======================================================================
  df = pd.read_csv(data_path, parse_dates=['trip_start_date', 'trip_dep_time', 'trip_arr_time'])
  df = pd.read_csv(data_path, parse_dates=['trip_start_date', 'trip_dep_time', 'trip_arr_time'])

Prepared data for next_day (extended):
  Features: ['hour', 'dow', 'is_rush_hour', 'is_weekend', 'is_night', 'is_match_day', 'occ_pct', 'is_match_day', 'is_holiday']
  Target: occ_next_day_ahead
  Samples: 62,124

  Train samples: 49,699
  Test samples:  12,425

  Training RandomForest (100 trees)...
  ✓ Training completed

  Evaluation Results:
    MAE:  75.754
    RMSE: 575.887
    R²:   -0.022

  Top 3 Important Features:
    occ_pct: 0.8888
    dow: 0.0972
    is_match_day: 0.0061

  ✓ Model saved: outputs\rq1_models\rf_next_day_extended.joblib

======================================================================
TRAINING SUMMARY
======================================================================
 horizon feature_set       MAE       RMSE        R²  samples
   30min        base 38.481843 319.138701  0.663928    12830
   30min    extended 36.818082 310.118154  0.682658    12830
      1h        base 55.201214 444.965534  0.132799    12821
      1h    extended 53.813813 427.466633  0.199666    12821
      3h        base 72.733355 603.380070  0.031725    12784
      3h    extended 72.734868 603.373782  0.031745    12784
next_day        base 75.732270 575.876413 -0.022231    12425
next_day    extended 75.754204 575.887367 -0.022270    12425

✓ Results saved: outputs/rq1_results/training_results.csv

```

<br>

### 4. Evaluation (Results & Visualization)

   `python -m src.evaluate`

``` bash
======================================================================
RQ1 EVALUATION & VISUALIZATION
======================================================================

======================================================================
RQ1 PERFORMANCE COMPARISON
======================================================================

                    MAE                   RMSE                    R²
feature_set       base   extended        base    extended      base  extended
horizon
1h           55.201214  53.813813  444.965534  427.466633  0.132799  0.199666
30min        38.481843  36.818082  319.138701  310.118154  0.663928  0.682658
3h           72.733355  72.734868  603.380070  603.373782  0.031725  0.031745
next_day     75.732270  75.754204  575.876413  575.887367 -0.022231 -0.022270

======================================================================
EXTERNAL FACTORS BENEFIT
======================================================================

 feature_set       base   extended     Δ MAE  % improvement
horizon
1h           55.201214  53.813813  1.387401           2.51
30min        38.481843  36.818082  1.663762           4.32
3h           72.733355  72.734868 -0.001513          -0.00
next_day     75.732270  75.754204 -0.021934          -0.03

✓ Plot saved: outputs\rq1_results\horizon_comparison.png

✓ RQ1 summary saved: outputs/rq1_results/rq1_summary.csv

 horizon feature_set    MAE    RMSE     R²  samples Performance
   30min        base 38.482 319.139  0.664    12830    Moderate
   30min    extended 36.818 310.118  0.683    12830    Moderate
      1h        base 55.201 444.966  0.133    12821        Weak
      1h    extended 53.814 427.467  0.200    12821        Weak
      3h        base 72.733 603.380  0.032    12784        Weak
      3h    extended 72.735 603.374  0.032    12784        Weak
next_day        base 75.732 575.876 -0.022    12425        Weak
next_day    extended 75.754 575.887 -0.022    12425        Weak

======================================================================
✅ RQ1 EVALUATION COMPLETED
======================================================================

```


Add the output data

[rq1_summary.csv](https://github.com/user-attachments/files/24725238/rq1_summary.csv)

[training_results.csv](https://github.com/user-attachments/files/24725239/training_results.csv)
