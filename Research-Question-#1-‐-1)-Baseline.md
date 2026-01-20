# Phase 1

## When using the internal features (RE5 & RE6 processed data)

<img width="1028" height="360" alt="horizon_comparison" src="https://github.com/user-attachments/assets/5dc55692-914e-42c4-a9bc-fd108694ee45" />

**MAE** : 30min -> next_day (Increasing)

**RMSE** : 30min -> next_day (Increasing)

**R²** : 30min -> next_day (Decreasing)

>  MAE (Mean Absolute Error) : Closer to 0 is ideal, which means the lower value is better

>  RMSE (Root Mean Squared Error) : Similar to MAE, but more sensitive to large errors

>  R² (R-squared) : 1.0 is perfect and 0.0 is using the mean only.
   e.g. R² = 0.12 → “The current model explains only 12% of the variance. The remaining 88% is driven by factors the model fails to capture”


<br>

**Short-term operations (30min-1h):**
- MAE ~42%p, R² ~0.10

**Medium-term (3h):**
- Performance decreased (R² = 0.04)

**Long-term (next_day):**
- Cannot predict (R² < 0)

<br>

It means,

``` text
(Methods)
We trained Random Forest models (n_estimators=100) for four 
prediction horizons: 30 minutes, 1 hour, 3 hours, and next day.

Baseline features included:
- Temporal: hour, day of week, rush hour, weekend, night
- Contextual: match day flag
- Historical: current occupancy percentage

Data was split 80/20 for training/testing.
```

``` text
(Results)
Baseline models achieved moderate performance for short-term 
forecasting (R² = 0.12 for 1-hour horizon) but failed for 
long-term prediction (R² < 0 for next-day).

Current occupancy was the dominant predictor (70%+ importance), 
suggesting heavy reliance on autocorrelation. Performance 
degradation beyond 3 hours indicates the need for external 
factors (weather, events).
```

***


### 2. Feature Engineering (Make Target)

   `python -m src.feature_engineer`


**Result**

``` bash
======================================================================
FEATURE ENGINEERING FOR RQ1 (Stop-based)
======================================================================
Loading processed data...
  ✓ RE5: 184,714 rows
  ✓ RE6: 469,713 rows

Creating stop-based horizon targets...
  Approach: Each stop's train sequence (dep_id + trip_dep_time)
  Processing 30min (1 trains ahead)...
  Processing 1h (2 trains ahead)...
  Processing 3h (6 trains ahead)...
  Processing next_day (48 trains ahead)...

  ✓ Original rows: 184,714
  ✓ Rows with valid targets: 184,661
  ✓ Dropped: 53

✓ Saved: data/processed/re5_with_targets.csv

Sample (first stop's train sequence):
      dep_id       trip_dep_time   occ_pct  occ_30min_ahead  occ_1h_ahead
0  900003200 2022-01-01 05:43:00  4.285714         0.680272      1.666667
1  900003200 2022-01-01 08:16:00  0.680272         1.666667      1.870748
2  900003200 2022-01-01 10:45:00  1.666667         1.870748      1.666667
3  900003200 2022-01-01 14:16:00  1.870748         1.666667      0.000000
4  900003200 2022-01-01 16:16:00  1.666667         0.000000      3.333333
5  900003200 2022-01-01 22:16:00  0.000000         3.333333      0.374150
6  900003200 2022-01-02 05:43:00  3.333333         0.374150      0.578231
7  900003200 2022-01-02 06:16:00  0.374150         0.578231      1.734694
8  900003200 2022-01-02 06:45:00  0.578231         1.734694      2.448980
9  900003200 2022-01-02 10:16:00  1.734694         2.448980      3.945578

======================================================================
✅ FEATURE ENGINEERING COMPLETED
======================================================================
```

<br>


### 3. Model training (RandomForest 4 horizons training)

   `python -m src.model_trainer`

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
  Samples: 184,661

  Train samples: 147,728
  Test samples:  36,933

  Training RandomForest (100 trees)...
  ✓ Training completed

  Evaluation Results:
    MAE:  42.597
    RMSE: 341.607
    R²:   0.094

  Top 3 Important Features:
    occ_pct: 0.6944
    hour: 0.1782
    is_match_day: 0.0691

  ✓ Model saved: outputs\rq1_models\rf_30min_base.joblib
======================================================================
TRAINING: 1h horizon | base features
======================================================================

Prepared data for 1h (base):
  Features: ['hour', 'dow', 'is_rush_hour', 'is_weekend', 'is_night', 'is_match_day', 'occ_pct']
  Target: occ_1h_ahead
  Samples: 184,609

  Train samples: 147,687
  Test samples:  36,922

  Training RandomForest (100 trees)...
  ✓ Training completed

  Evaluation Results:
    MAE:  41.893
    RMSE: 314.709
    R²:   0.117

  Top 3 Important Features:
    occ_pct: 0.7468
    hour: 0.1708
    is_rush_hour: 0.0308

  ✓ Model saved: outputs\rq1_models\rf_1h_base.joblib
======================================================================
TRAINING: 3h horizon | base features
======================================================================

Prepared data for 3h (base):
  Features: ['hour', 'dow', 'is_rush_hour', 'is_weekend', 'is_night', 'is_match_day', 'occ_pct']
  Target: occ_3h_ahead
  Samples: 184,401

  Train samples: 147,520
  Test samples:  36,881

  Training RandomForest (100 trees)...
  ✓ Training completed

  Evaluation Results:
    MAE:  45.293
    RMSE: 344.320
    R²:   0.036

  Top 3 Important Features:
    occ_pct: 0.4631
    hour: 0.3577
    is_match_day: 0.1295

  ✓ Model saved: outputs\rq1_models\rf_3h_base.joblib
======================================================================
TRAINING: next_day horizon | base features
======================================================================

Prepared data for next_day (base):
  Features: ['hour', 'dow', 'is_rush_hour', 'is_weekend', 'is_night', 'is_match_day', 'occ_pct']
  Target: occ_next_day_ahead
  Samples: 182,392

  Train samples: 145,913
  Test samples:  36,479

  Training RandomForest (100 trees)...
  ✓ Training completed

  Evaluation Results:
    MAE:  51.403
    RMSE: 448.286
    R²:   -0.002

  Top 3 Important Features:
    occ_pct: 0.6939
    dow: 0.1453
    hour: 0.1414

  ✓ Model saved: outputs\rq1_models\rf_next_day_base.joblib

======================================================================
TRAINING SUMMARY
======================================================================
 horizon feature_set       MAE       RMSE        R²  samples
   30min        base 42.597441 341.607170  0.093821    36933
      1h        base 41.893061 314.709278  0.116716    36922
      3h        base 45.293076 344.320339  0.035786    36881
next_day        base 51.403050 448.286101 -0.002243    36479

✓ Results saved: outputs/rq1_results/training_results.csv
```

<br>

### 4. Evaluation (Results & Visualization)

   `python -m src.model_trainer`

``` bash
======================================================================
RQ1 EVALUATION & VISUALIZATION
======================================================================

======================================================================
RQ1 PERFORMANCE COMPARISON
======================================================================

                    MAE        RMSE        R²
feature_set       base        base      base
horizon
1h           41.893061  314.709278  0.116716
30min        42.597441  341.607170  0.093821
3h           45.293076  344.320339  0.035786
next_day     51.403050  448.286101 -0.002243

✓ Plot saved: outputs\rq1_results\horizon_comparison.png

✓ RQ1 summary saved: outputs/rq1_results/rq1_summary.csv

 horizon feature_set    MAE    RMSE     R²  samples Performance
   30min        base 42.597 341.607  0.094    36933        Weak
      1h        base 41.893 314.709  0.117    36922        Weak
      3h        base 45.293 344.320  0.036    36881        Weak
next_day        base 51.403 448.286 -0.002    36479        Weak

======================================================================
✅ RQ1 EVALUATION COMPLETED
======================================================================

Key Findings:
1. Performance degrades as prediction horizon increases (expected)
2. Base features achieve reasonable accuracy for short-term forecasting
3. Next step: Add external factors (weather, events) to improve performance
```


Add the output data


[rq1_summary.csv](https://github.com/user-attachments/files/24724815/rq1_summary.csv)

[training_results.csv](https://github.com/user-attachments/files/24724816/training_results.csv)
