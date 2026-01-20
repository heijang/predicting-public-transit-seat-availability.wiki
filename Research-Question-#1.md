# RQ1 -  Performance & Horizons

## RQ1. How do external factors improve seat availability prediction accuracy across different prediction horizons?

In detail,
### "How do external factors (e.g., weather, events, holidays) improve seat availability prediction accuracy across different prediction horizons (30 minutes, 1 hour, 3 hours, next day), and what does this imply for short-term operations versus passenger trip planning?"


### 1. Load the data

   `python -m src.data_loader`

<br>

From Feature Engineering to Evaluation, you can see other pages.

Now, there are two results of RQ1.

1. Evaluate with Baseline

   - Evaluate the four horizon with only internal features.

   Check the result -> https://github.com/heijang/predicting-public-transit-seat-availability/wiki/Research-Question-%231-%E2%80%90-1)-Baseline


2. Evaluate with External data

   - Weather Data (OpenWeatherMap API, etc.) # If Possible

   - Event Data (Match day, Concert, etc.)

   - Holiday Data

   Check the result -> https://github.com/heijang/predicting-public-transit-seat-availability/wiki/Research-Question-%231-%E2%80%90-2)-External-Flags