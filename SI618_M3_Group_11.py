# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo>=0.25,<0.26",
#     "matplotlib>=3.8,<4",
#     "numpy>=2,<3",
#     "pandas>=2.2,<3",
#     "scikit-learn>=1.5,<2",
# ]
# ///

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from datetime import timedelta
    from hashlib import sha256
    from io import BytesIO

    import marimo as mo
    import numpy as np
    import pandas as pd

    return BytesIO, mo, np, pd, sha256, timedelta


@app.cell
def _(mo):
    mo.md(r"""
    # Title and group

    **Working title:** Predicting Hourly NYC Citi Bike Ridership with Calendar and Weather Data

    **Group name:** Group 11

    **Group members:**

    - Yanran Chen — **uniqname:** yanranc
    - Hanyang Liu — **uniqname:** hanyliu
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Response to feedback

    The M2 feedback noted that our every-second-day subset contained only
    **13 rainy hours, including 6 on weekends**. M3 keeps the hourly unit and
    reserves a contiguous quarter for evaluation. We report errors and
    sample counts for rainy weekday and weekend hours. Several hours can
    come from the same storm, so those rows can still be related.

    The feedback also supported our plan to test the models on an earlier year. We score the frozen
    models on October–December 2023 and report that comparison below. The primary
    2024 test uses October–December of the same year as development.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## The prediction task

    At the start of each New York local hour, predict how many Citi Bike
    trips will **start during that hour**. We ask whether recent weather
    improves on a calendar-based prediction. This builds on the precipitation
    and temperature questions from M2. We will use weekday and weekend error
    groups to revisit the third M2 question.

    The unit is one elapsed hour, keyed by UTC. The M2 pipeline streamed and
    cleaned NYC trip records, counted valid trips by local start hour, and
    joined the counts to Central Park NOAA LCD weather on the UTC hour
    (`src/pipeline.py`, `src/fetch_hourly_weather.py` and
    `src/validate_hourly.py`). The notebook includes the modelling columns from
    `data/processed/hourly_bike_weather_2024.csv`. The earlier-year extract comes
    from `src/build_2023_backtest.py`. Both extracts are stored with the notebook.

    ### Features and leakage checks

    | Input or field | Role at the prediction cutoff |
    | :--- | :--- |
    | New York local hour, weekday, hour of week and cyclical month | Calendar inputs known in advance. Hour of week combines weekday and clock hour. |
    | Central Park temperature and precipitation from two UTC hours earlier | Weather inputs from a completed observation window. The historical extract does not record when each report first became available, so availability within the assumed delay is unverified. |
    | Target-hour rain and weekend labels | Used to group errors after prediction. The weekday feature already captures the calendar information. |
    | Target-hour ride count, member/casual counts and target-hour weather | Excluded from the feature allowlist. The total ride count is the target. |

    We tune models on January–September 2024 and reserve October–December for
    final evaluation. The baseline predicts the training mean for the same
    local weekday and clock hour, with the overall training mean as fallback.
    """)
    return


@app.cell
def _(pd, timedelta):
    local_tz = "America/New_York"
    period_start = pd.Timestamp("2024-01-01", tz=local_tz).tz_convert("UTC")
    period_end = pd.Timestamp("2025-01-01", tz=local_tz).tz_convert("UTC")
    test_start = pd.Timestamp("2024-10-01", tz=local_tz).tz_convert("UTC")
    weather_lag = timedelta(hours=2)
    validation_gap = timedelta(hours=24)
    return (
        local_tz,
        period_end,
        period_start,
        test_start,
        validation_gap,
        weather_lag,
    )


@app.cell
def _(load_hourly_input, pd, period_end, period_start):
    hourly, source_sha256 = load_hourly_input("2024")
    hourly["hour_start_utc"] = pd.to_datetime(hourly["hour_start_utc"], utc=True)
    hourly = hourly.set_index("hour_start_utc").sort_index()

    _expected_grid = pd.date_range(period_start, period_end, freq="h", inclusive="left")
    assert hourly.index.equals(_expected_grid), "Expected a unique, continuous UTC grid"
    assert hourly["weather_source"].eq("noaa_lcd").all(), "Weather source changed"
    assert hourly["hourly_rides"].isna().equals(hourly["dst_flag"].eq("fall_ambiguous"))
    assert hourly["hourly_rides"].dropna().ge(0).all()
    assert hourly["precipitation_mm"].dropna().ge(0).all()
    return hourly, source_sha256


@app.cell
def _(hourly, local_tz, np, weather_lag):
    calendar_features = [
        "local_hour", "local_weekday", "local_hour_of_week", "month_sin", "month_cos"
    ]
    weather_features = ["lagged_temperature_c", "lagged_precipitation_mm"]
    def calendar_examples(source):
        _local = source.index.tz_convert(local_tz)
        _month_angle = 2 * np.pi * (_local.month - 1) / 12
        _examples = source[["hourly_rides", "is_rainy"]].rename(
            columns={"is_rainy": "target_hour_rainy"}
        )
        return _examples.assign(
            local_hour=_local.hour,
            local_weekday=_local.dayofweek,
            local_hour_of_week=24 * _local.dayofweek + _local.hour,
            month_sin=np.sin(_month_angle),
            month_cos=np.cos(_month_angle),
            weather_hour_utc=source.index - weather_lag,
        )

    _examples = calendar_examples(hourly)
    _weather = hourly[["temperature_c", "precipitation_mm"]].set_axis(
        weather_features, axis="columns"
    )
    # Join on exact elapsed time before excluding any missing targets or weather.
    examples = _examples.join(_weather, on="weather_hour_utc", validate="one_to_one")
    assert examples.index.equals(hourly.index)
    assert (examples.index - examples["weather_hour_utc"] == weather_lag).all()
    assert examples[calendar_features].notna().all().all()
    return calendar_examples, calendar_features, examples, weather_features


@app.cell
def _(examples, pd, test_start, weather_features):
    _windows = {
        "Development · Jan–Sep 2024": examples.loc[examples.index < test_start],
        "Held out · Oct–Dec 2024": examples.loc[examples.index >= test_start],
    }
    _records = []
    _eligible = {}
    for _period, _frame in _windows.items():
        _missing_rides = _frame["hourly_rides"].isna()
        _missing_weather = _frame[weather_features].isna().any(axis="columns")
        _usable = _frame.loc[~(_missing_rides | _missing_weather)]
        _eligible[_period] = _usable
        _records.append(
            {
                "Period": _period,
                "UTC hours": len(_frame),
                "Missing rides": int(_missing_rides.sum()),
                "Missing lagged weather": int(_missing_weather.sum()),
                "Missing both": int((_missing_rides & _missing_weather).sum()),
                "Eligible hours": len(_usable),
            }
        )
    development, holdout_2024 = _eligible.values()
    assert development.index.max() < test_start <= holdout_2024.index.min()
    split_audit = pd.DataFrame(_records)
    return development, holdout_2024, split_audit


@app.cell
def _(mo, source_sha256, split_audit):
    mo.vstack(
        [
            mo.md(
                f"""
                ### Input and split audit

                The 2024 modelling extract SHA-256 begins with `{source_sha256[:12]}`. The two missing
                ride targets are the repeated local hour at the fall daylight saving
                transition. The first two hours have no preceding weather in the 2024
                table. Every model will use the same eligible hours.
                """
            ),
            mo.ui.table(split_audit, selection=None, pagination=False),
        ]
    )
    return


@app.cell
def _(development, local_tz, np, pd, test_start, validation_gap):
    _boundaries = pd.DatetimeIndex(
        ["2024-04-01", "2024-06-01", "2024-08-01", "2024-10-01"], tz=local_tz
    ).tz_convert("UTC")
    assert _boundaries[-1] == test_start
    validation_splits = []
    _index = development.index
    for _start, _end in zip(_boundaries[:-1], _boundaries[1:]):
        _train = np.flatnonzero(_index < _start - validation_gap)
        _validation = np.flatnonzero((_index >= _start) & (_index < _end))
        assert len(_train) and len(_validation)
        assert _index[_train[-1]] < _start - validation_gap <= _index[_validation[0]]
        validation_splits.append((_train, _validation))
    return (validation_splits,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Models

    ### Calendar baseline on the development folds

    Each fold trains on the months preceding its validation window, with a
    24-hour gap at the boundary. We evaluate April–May, June–July and
    August–September. MAE measures the average absolute error in rides per
    hour. RMSE gives more weight to large errors.
    """)
    return


@app.cell
def _(development, local_tz, pd, validation_splits):
    def predict_calendar_baseline(training, examples_to_predict):
        calendar_keys = ["local_weekday", "local_hour"]
        schedule = training.groupby(calendar_keys)["hourly_rides"].mean()
        prediction = examples_to_predict.join(
            schedule.rename("prediction"), on=calendar_keys, validate="many_to_one"
        )["prediction"]
        return prediction.fillna(training["hourly_rides"].mean())

    _rows = []
    for _fold, (_train, _validation) in enumerate(validation_splits, start=1):
        _training_rows = development.iloc[_train]
        _validation_rows = development.iloc[_validation]
        _prediction = predict_calendar_baseline(_training_rows, _validation_rows)
        _error = _prediction - _validation_rows["hourly_rides"]
        assert _error.notna().all()
        _rows.append(
            {
                "Fold": _fold,
                "Validation months": (
                    f"{_validation_rows.index[0].tz_convert(local_tz):%b}–"
                    f"{_validation_rows.index[-1].tz_convert(local_tz):%b}"
                ),
                "Training hours": len(_training_rows),
                "Validation hours": len(_validation_rows),
                "MAE": _error.abs().mean(),
                "RMSE": _error.pow(2).mean() ** 0.5,
            }
        )
    baseline_cv = pd.DataFrame(_rows)
    return baseline_cv, predict_calendar_baseline


@app.cell
def _(baseline_cv, mo):
    mo.vstack(
        [
            mo.ui.table(
                baseline_cv.round({"MAE": 1, "RMSE": 1}),
                selection=None,
                pagination=False,
            ),
            mo.md(
                f"The baseline averaged **{baseline_cv['MAE'].mean():,.1f} rides per hour "
                "of absolute error** across the three development folds. "
                "The October–December scores appear in Evaluation."
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Ridge and random forest

    Ridge uses a separate category for each hour of the week to learn patterns
    such as the Monday morning commute. Its continuous inputs are standardized
    within each fit. Random forest uses the weekday and clock hour directly and
    can learn nonlinear patterns and interactions. Both use the same cyclical
    month encoding and the same two lagged weather fields in their weather variants.

    Each model is fit with and without lagged weather on identical development
    folds. We tune Ridge's penalty and the forest's depth and minimum leaf size.
    All forests use 200 trees and seed 618. The search minimizes mean fold MAE,
    and predictions are clipped at zero for scoring because ride counts are
    nonnegative. Each selected pipeline is refit on the full development period.
    """)
    return


@app.cell
def _(calendar_features, weather_features):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    def make_candidate(family, include_weather):
        extra = weather_features if include_weather else []
        if family == "Ridge":
            numeric = ["month_sin", "month_cos"] + extra
            columns = ["local_hour_of_week"] + numeric
            preprocess = ColumnTransformer(
                [
                    (
                        "hour_of_week",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ["local_hour_of_week"],
                    ),
                    ("numeric", StandardScaler(), numeric),
                ]
            )
            return (
                make_pipeline(preprocess, Ridge()),
                columns,
                {"ridge__alpha": [0.1, 1.0, 10.0]},
                {"ridge__alpha": 1.0},
            )
        columns = [name for name in calendar_features if name != "local_hour_of_week"] + extra
        return (
            RandomForestRegressor(n_estimators=200, random_state=618, n_jobs=2),
            columns,
            {"max_depth": [None, 12], "min_samples_leaf": [1, 5, 15]},
            {"max_depth": None, "min_samples_leaf": 1},
        )

    return (make_candidate,)


@app.cell
def _(development, make_candidate, np, pd, validation_splits):
    from sklearn.model_selection import GridSearchCV

    def predict_nonnegative(estimator, features):
        return np.maximum(estimator.predict(features), 0)

    def negative_mae(estimator, features, target):
        return -np.abs(predict_nonnegative(estimator, features) - target).mean()

    def settings_label(params):
        if "ridge__alpha" in params:
            return f"alpha={params['ridge__alpha']:g}"
        depth = params["max_depth"] if params["max_depth"] is not None else "unlimited"
        return f"depth={depth}, min leaf={params['min_samples_leaf']}"

    _selection_rows = []
    _grid_rows = []
    fitted_models = {}
    model_features = {}
    selected_model_params = {}
    for _family in ("Ridge", "Random forest"):
        for _inputs, _include_weather in (("Calendar", False), ("Calendar + weather", True)):
            _candidate, _features, _grid, _reference = make_candidate(
                _family, _include_weather
            )
            _search = GridSearchCV(
                _candidate, _grid, cv=validation_splits, scoring=negative_mae,
                refit=True, error_score="raise",
            ).fit(development[_features], development["hourly_rides"])

            _key = (_family, _inputs)
            fitted_models[_key] = _search.best_estimator_
            model_features[_key] = _features
            selected_model_params[_key] = _search.best_params_
            _results = _search.cv_results_
            _ref_index = _results["params"].index(_reference)
            _selection_rows.append({
                "Model": _family,
                "Inputs": _inputs,
                "Selected settings": settings_label(_search.best_params_),
                "Reference MAE": -_results["mean_test_score"][_ref_index],
                "Selected MAE": -_search.best_score_,
            })
            for _i, _params in enumerate(_results["params"]):
                _grid_rows.append({
                    "Model": _family,
                    "Inputs": _inputs,
                    "Settings": settings_label(_params),
                    "Apr–May": -_results["split0_test_score"][_i],
                    "Jun–Jul": -_results["split1_test_score"][_i],
                    "Aug–Sep": -_results["split2_test_score"][_i],
                    "Mean MAE": -_results["mean_test_score"][_i],
                })

    model_selection = pd.DataFrame(_selection_rows)
    model_cv_grid = pd.DataFrame(_grid_rows)
    _best = model_selection.loc[model_selection["Selected MAE"].idxmin()]
    preferred_model = (_best["Model"], _best["Inputs"])
    return (
        fitted_models, model_cv_grid, model_features, model_selection,
        predict_nonnegative, preferred_model, selected_model_params,
    )


@app.cell
def _(baseline_cv, mo, model_cv_grid, model_selection, pd, preferred_model):
    _weather_rows = []
    for _family, _results in model_selection.groupby("Model", sort=False):
        _selected = _results.set_index("Inputs")
        _weather = _selected.loc["Calendar + weather"]
        _same_setting_calendar = model_cv_grid.loc[
            model_cv_grid["Model"].eq(_family)
            & model_cv_grid["Inputs"].eq("Calendar")
            & model_cv_grid["Settings"].eq(_weather["Selected settings"]),
            "Mean MAE",
        ].item()
        _weather_rows.append({
            "Model": _family,
            "Calendar MAE": _selected.loc["Calendar", "Selected MAE"],
            "With weather MAE": _weather["Selected MAE"],
            "MAE reduction at matched settings": _same_setting_calendar - _weather["Selected MAE"],
        })
    weather_comparison_cv = pd.DataFrame(_weather_rows)
    _best = model_selection.loc[model_selection["Selected MAE"].idxmin(), "Selected MAE"]
    mo.vstack([
        mo.md(
            f"### Development results\n\n"
            f"**{preferred_model[0]} · {preferred_model[1]}** had the lowest model "
            f"validation MAE (**{_best:,.1f} rides per hour**). The calendar "
            f"baseline averaged **{baseline_cv['MAE'].mean():,.1f}** on the same folds."
        ),
        mo.ui.table(model_selection.round(1), selection=None, pagination=False),
        mo.md(
            "The first two MAE columns below compare the separately tuned variants. "
            "The last column compares the versions at the weather model's selected "
            "settings. A positive reduction favors adding weather."
        ),
        mo.ui.table(weather_comparison_cv.round(1), selection=None, pagination=False),
        mo.accordion({
            "View all settings and fold scores": mo.ui.table(
                model_cv_grid.round(1), selection=None, pagination=False
            )
        }),
    ])
    return (weather_comparison_cv,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Evaluation

    We scored the calendar baseline and both feature sets for Ridge and random
    forest on the same eligible hours in October–December 2024. Model settings
    and the preferred version came from January–September validation.

    We chose **MAE** because it answers a practical question: how many ride
    starts does a forecast miss per hour, on average? Each extra missed ride
    carries the same weight, whether the forecast is high or low. **RMSE**
    shows how much occasional large misses matter. **Mean signed
    error** is prediction minus actual, so a positive value indicates overall
    overprediction.
    """)
    return


@app.cell
def _(
    development, fitted_models, holdout_2024, model_features, np, pd,
    predict_calendar_baseline, predict_nonnegative, preferred_model, selected_model_params,
):
    from sklearn.base import clone

    _actual = holdout_2024["hourly_rides"]
    _predictions = {"Calendar baseline": predict_calendar_baseline(development, holdout_2024)}
    _weather_comparisons = []
    for _key, _estimator in fitted_models.items():
        _features = model_features[_key]
        _predictions[" · ".join(_key)] = predict_nonnegative(
            _estimator, holdout_2024[_features]
        )

    # Also match hyperparameters so the weather comparison changes only the inputs.
    for _family in ("Ridge", "Random forest"):
        _calendar_key = (_family, "Calendar")
        _weather_key = (_family, "Calendar + weather")
        _calendar_model = fitted_models[_calendar_key]
        _calendar_features = model_features[_calendar_key]
        _weather_params = selected_model_params[_weather_key]
        if selected_model_params[_calendar_key] != _weather_params:
            _calendar_model = clone(_calendar_model).set_params(**_weather_params).fit(
                development[_calendar_features], development["hourly_rides"]
            )
        _calendar_prediction = predict_nonnegative(_calendar_model, holdout_2024[_calendar_features])
        _calendar_mae = np.abs(_calendar_prediction - _actual).mean()
        _weather_mae = np.abs(_predictions[" · ".join(_weather_key)] - _actual).mean()
        _weather_comparisons.append({
            "Model": _family,
            "Calendar MAE": _calendar_mae,
            "With weather MAE": _weather_mae,
            "MAE reduction": _calendar_mae - _weather_mae,
        })

    holdout_predictions = pd.DataFrame(_predictions, index=holdout_2024.index)
    assert np.isfinite(holdout_predictions.to_numpy()).all()
    assert holdout_predictions.ge(0).all().all()
    _errors = holdout_predictions.sub(_actual, axis="index")
    holdout_scores = pd.DataFrame({
        "Hours": len(_actual),
        "MAE": _errors.abs().mean(),
        "RMSE": _errors.pow(2).mean().pow(0.5),
        "Mean signed error": _errors.mean(),
    }).rename_axis("Model").reset_index()
    weather_comparison_q4 = pd.DataFrame(_weather_comparisons)
    preferred_label = " · ".join(preferred_model)
    return holdout_predictions, holdout_scores, preferred_label, weather_comparison_q4


@app.cell
def _(holdout_scores, mo, preferred_label, weather_comparison_q4):
    _mae = holdout_scores.set_index("Model")["MAE"]
    _baseline = _mae.loc["Calendar baseline"]
    _preferred = _mae.loc[preferred_label]
    _change = 100 * (_baseline - _preferred) / _baseline
    _direction = "lower" if _change >= 0 else "higher"
    mo.vstack([
        mo.md(
            f"The validation-selected **{preferred_label}** had test MAE of "
            f"**{_preferred:,.1f}** against **{_baseline:,.1f}** for the weekly "
            f"calendar baseline, **{abs(_change):.1f}% {_direction}**."
        ),
        mo.ui.table(holdout_scores.round(1), selection=None, pagination=False),
        mo.md(
            "### Weather comparison at matched settings\n\n"
            "Within each model family, the calendar-only version below uses the "
            "settings selected for the weather version. A positive reduction "
            "favors including lagged weather."
        ),
        mo.ui.table(weather_comparison_q4.round(1), selection=None, pagination=False),
    ])
    return


@app.cell
def _(holdout_2024, holdout_predictions, preferred_label):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    _actual = holdout_2024["hourly_rides"]
    _predicted = holdout_predictions[preferred_label]
    _limit = 1.05 * max(_actual.max(), _predicted.max())
    _fig, _ax = plt.subplots(figsize=(6.6, 5.9), layout="constrained")
    _ax.scatter(_actual, _predicted, s=11, alpha=0.30, color="#205F9A", edgecolors="none")
    _ax.plot([0, _limit], [0, _limit], linestyle="--", color="#333333", label="Exact prediction")
    _ax.set(
        xlim=(0, _limit), ylim=(0, _limit),
        xlabel="Actual ride starts per hour", ylabel="Predicted ride starts per hour",
        title=f"Predicted vs. actual rides\nOct–Dec 2024 · {len(_actual):,} hours",
    )
    _ax.set_aspect("equal", adjustable="box")
    _ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    _ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    _ax.legend(loc="upper left", frameon=False)
    _ax.grid(alpha=0.18)
    _fig
    return


@app.cell
def _(holdout_2024, holdout_predictions, local_tz, np, preferred_label):
    _local = holdout_2024.index.tz_convert(local_tz)
    _peak = (
        holdout_2024["local_hour"].between(7, 9)
        | holdout_2024["local_hour"].between(16, 19)
    )
    _errors = holdout_2024[
        ["hourly_rides", "target_hour_rainy", "lagged_precipitation_mm"]
    ].rename(
        columns={"hourly_rides": "Actual", "lagged_precipitation_mm": "Lagged rain (mm)"}
    )
    _errors["New York hour"] = _local.strftime("%Y-%m-%d %H:%M %Z")
    _errors["Day type"] = np.where(_local.dayofweek >= 5, "Weekend", "Weekday")
    _errors["Target-hour weather"] = (
        _errors.pop("target_hour_rainy").map({True: "Rainy", False: "Dry"}).fillna("Unknown")
    )
    _errors["Time window"] = np.where(_peak, "Peak window", "Other hours")
    _errors["Predicted"] = holdout_predictions[preferred_label]
    _errors["Signed error"] = _errors["Predicted"] - _errors["Actual"]
    _errors["Absolute error"] = _errors["Signed error"].abs()

    error_by_weather_and_day = _errors.groupby(
        ["Target-hour weather", "Day type"], as_index=False
    ).agg(
        Hours=("Signed error", "size"),
        MAE=("Absolute error", "mean"),
        **{"Mean signed error": ("Signed error", "mean")},
    )
    error_by_window = _errors.groupby("Time window", as_index=False).agg(
        Hours=("Signed error", "size"),
        MAE=("Absolute error", "mean"),
        **{"Mean signed error": ("Signed error", "mean")},
    )
    assert error_by_weather_and_day["Hours"].sum() == len(_errors)
    assert error_by_window["Hours"].sum() == len(_errors)
    largest_errors = _errors.nlargest(5, "Absolute error")[
        [
            "New York hour", "Target-hour weather", "Day type", "Time window",
            "Actual", "Predicted", "Signed error", "Lagged rain (mm)",
        ]
    ].reset_index(drop=True)
    return error_by_weather_and_day, error_by_window, largest_errors


@app.cell
def _(error_by_weather_and_day, error_by_window, largest_errors, mo):
    _peak_count = int(largest_errors["Time window"].eq("Peak window").sum())
    _under_count = int(largest_errors["Signed error"].lt(0).sum())
    _largest_count = len(largest_errors)
    _higher_mae = error_by_weather_and_day.loc[
        error_by_weather_and_day["Target-hour weather"].ne("Unknown")
    ].sort_values("MAE", ascending=False).iloc[0]
    _worst = largest_errors.iloc[0]
    mo.vstack([
        mo.md(
            "### Where the preferred model missed\n\n"
            "Rain describes the weather observed during the target hour and is "
            "used here to group errors. The local peak windows are 07:00–09:59 "
            "and 16:00–19:59 on every day."
        ),
        mo.ui.table(error_by_weather_and_day.round(1), selection=None, pagination=False),
        mo.ui.table(error_by_window.round(1), selection=None, pagination=False),
        mo.md(
            f"Among groups with known target-hour rain, **{_higher_mae['Target-hour weather'].lower()} "
            f"{_higher_mae['Day type'].lower()} hours** had the highest MAE "
            f"(**{_higher_mae['MAE']:,.1f}**, {_higher_mae['Hours']} hours). "
            f"Of the {_largest_count} largest individual errors, {_peak_count} fell "
            f"in the peak windows and {_under_count} were underpredictions."
        ),
        mo.ui.table(
            largest_errors.drop(columns="Lagged rain (mm)").round(0),
            selection=None,
            pagination=False,
        ),
        mo.md(
            f"The largest miss was **{_worst['New York hour']}**. The model "
            f"predicted **{_worst['Predicted']:,.0f}** rides for **{_worst['Actual']:,.0f}** "
            f"actual starts. The target hour was classified as "
            f"**{_worst['Target-hour weather'].lower()}**, and the report used as input "
            f"recorded **{_worst['Lagged rain (mm)']:g} mm** two hours earlier. "
            "Lagged observations can miss changes between the two hours. "
            "Several rainy hours may come from the same storm."
        ),
    ])
    return


@app.cell
def _(
    fitted_models, holdout_2024, holdout_predictions, model_features, np, pd,
    predict_nonnegative, preferred_label, preferred_model,
):
    _estimator = fitted_models[preferred_model]
    _features = holdout_2024[model_features[preferred_model]]
    _target = holdout_2024["hourly_rides"].to_numpy()
    _original_mae = np.abs(holdout_predictions[preferred_label].to_numpy() - _target).mean()
    _groups = {
        "Hour and weekday": ["local_hour", "local_weekday", "local_hour_of_week"],
        "Seasonal position": ["month_sin", "month_cos"],
        "Temperature two hours earlier": ["lagged_temperature_c"],
        "Rain two hours earlier": ["lagged_precipitation_mm"],
        "Temperature and rain together": ["lagged_temperature_c", "lagged_precipitation_mm"],
    }
    _rng = np.random.default_rng(618)
    _orders = [_rng.permutation(len(_features)) for _ in range(15)]
    _result = []
    for _group, _columns in _groups.items():
        _active = [name for name in _columns if name in _features]
        if not _active:
            continue
        _shuffled = _features.copy()
        _values = _features[_active].to_numpy()
        _changes = []
        for _order in _orders:
            _shuffled[_active] = _values[_order]
            _prediction = predict_nonnegative(_estimator, _shuffled)
            _changes.append(np.abs(_prediction - _target).mean() - _original_mae)
        _result.append({"Inputs shuffled": _group, "Mean increase in MAE": np.mean(_changes)})

    feature_importance_q4 = pd.DataFrame(_result).sort_values(
        "Mean increase in MAE", ascending=False, ignore_index=True
    )
    return (feature_importance_q4,)


@app.cell
def _(development, holdout_2024, np, predict_nonnegative, selected_model_params):
    from sklearn.ensemble import RandomForestRegressor as _Forest

    # Refit the weather forest's settings on other input sets, scored on the same test hours.
    _calendar = ["local_hour", "local_weekday", "month_sin", "month_cos"]
    _input_sets = {
        "Calendar + temperature": _calendar + ["lagged_temperature_c"],
        "Calendar + rain": _calendar + ["lagged_precipitation_mm"],
        "Hour, weekday and weather": [
            "local_hour", "local_weekday", "lagged_temperature_c", "lagged_precipitation_mm"
        ],
    }
    _settings = selected_model_params[("Random forest", "Calendar + weather")]
    forest_input_check = {}
    for _name, _columns in _input_sets.items():
        _forest = _Forest(n_estimators=200, random_state=618, n_jobs=2, **_settings).fit(
            development[_columns], development["hourly_rides"]
        )
        _prediction = predict_nonnegative(_forest, holdout_2024[_columns])
        forest_input_check[_name] = np.abs(_prediction - holdout_2024["hourly_rides"]).mean()
    return (forest_input_check,)


@app.cell
def _(
    error_by_weather_and_day, feature_importance_q4, forest_input_check, holdout_scores, mo,
    preferred_label, preferred_model, weather_comparison_q4,
):
    _leader = feature_importance_q4.iloc[0]
    _scores = holdout_scores.set_index("Model")
    _preferred_mae = _scores.loc[preferred_label, "MAE"]
    _baseline_mae = _scores.loc["Calendar baseline", "MAE"]
    _weather_pair = weather_comparison_q4.set_index("Model").loc[preferred_model[0]]
    _weather_mae = _weather_pair["With weather MAE"]
    _calendar_mae = _weather_pair["Calendar MAE"]
    _rainy = error_by_weather_and_day.loc[
        error_by_weather_and_day["Target-hour weather"].eq("Rainy")
    ].set_index("Day type")
    _weekday = _rainy.loc["Weekday"]
    _weekend = _rainy.loc["Weekend"]
    mo.vstack([
        mo.md(
            f"""
            ## Answer

            **Recent weather improved prediction.** The selected **{preferred_label}**
            averaged **{_preferred_mae:,.1f} rides per hour of absolute error** on the
            2024 holdout. The weekly calendar rule averaged **{_baseline_mae:,.1f}**.
            Within {_weather_pair.name}, using the same settings, the calendar
            model scored **{_calendar_mae:,.1f}** and adding weather brought that
            to **{_weather_mae:,.1f}**. That comparison starts from a calendar
            forest that performed worse than the weekly rule. Training covered
            January–September, so the forest had never seen the October–December
            combinations of the two month features.

            A check using the same forest settings and test hours found an MAE of
            **{forest_input_check['Calendar + temperature']:,.1f}** when we added
            only temperature to the calendar and
            **{forest_input_check['Calendar + rain']:,.1f}** when we added only rain.
            Keeping both weather inputs but dropping the month features gave
            **{forest_input_check['Hour, weekday and weather']:,.1f}**. Temperature supplied the
            larger gain and may help the forest recognize seasonal conditions.
            The comparison cannot distinguish seasonal information from the value
            of knowing how warm a particular hour was. Ridge gained
            **{weather_comparison_q4.set_index('Model').loc['Ridge', 'MAE reduction']:,.1f}**
            rides per hour in MAE from the same weather inputs. The size of the
            gain therefore depends on how the model represents the calendar.

            ### Which inputs drove the predictions?

            Shuffling **{_leader['Inputs shuffled'].lower()}** raised test MAE the
            most, by **{_leader['Mean increase in MAE']:,.1f} rides per hour** on
            average. For each row below, we shuffled that field or group together
            15 times across the same test hours, without refitting the model.
            Groups overlap, and shuffling can break natural links between
            weather and season. The values describe this fitted model on the
            test period and should not be added together.
            """
        ),
        mo.ui.table(feature_importance_q4.round(1), selection=None, pagination=False),
        mo.md(
            f"""
            ### How this relates to Milestone 2

            - **Rain.** M2 found about **56% fewer rides** in a rainy hour than
              a comparable dry hour. M3 evaluated a forecast setup that uses
              earlier weather, and the paired model comparison shows that
              earlier temperature and rain together improved prediction.
              The largest miss illustrates what happens when rain changes
              between the input observation and the target hour.
            - **Temperature.** M2 estimated a curved same-hour relationship.
              The feature shuffle assesses the value of earlier temperature
              for this model. The shape of M2's relationship would require a
              separate check.
            - **Weekdays and weekends.** M2 estimated a larger rain drop on
              weekends. In M3, mean signed error in rainy hours was
              **{_weekday['Mean signed error']:+,.1f}** on weekdays
              ({int(_weekday['Hours'])} hours) and
              **{_weekend['Mean signed error']:+,.1f}** on weekends
              ({int(_weekend['Hours'])} hours). The model overpredicted rides
              on average in both groups, especially on rainy weekends. That
              direction is consistent with M2's larger weekend rain drop,
              though forecast errors alone cannot establish that relationship.
              Several of the weekend hours may come from the same storm.

            These results describe one station and one quarter in 2024.
            They support using earlier weather as a predictor in this setup.
            Establishing a causal effect, real-time report availability or
            performance beyond the two evaluated quarters would require additional evidence.
            """
        ),
    ])
    return


@app.cell
def _(
    calendar_examples, development, fitted_models, load_hourly_input, local_tz, model_features,
    np, pd, predict_calendar_baseline, predict_nonnegative, weather_features,
):
    _raw, _ = load_hourly_input("2023_q4")
    _raw.index = pd.to_datetime(_raw.pop("hour_start_utc"), utc=True)
    _grid = pd.date_range("2023-10-01", "2024-01-01", tz=local_tz, freq="h", inclusive="left")
    assert _raw.index.equals(_grid.tz_convert("UTC"))
    assert _raw["hourly_rides"].isna().equals(_raw["dst_flag"].eq("fall_ambiguous"))
    assert _raw["weather_source"].eq("noaa_lcd").all()
    _observed = _raw[["temperature_c", "precipitation_mm"]].shift(2)
    np.testing.assert_allclose(_raw[weather_features].iloc[2:], _observed.iloc[2:], equal_nan=True)
    _external = calendar_examples(_raw).join(_raw[weather_features]).dropna(
        subset=["hourly_rides", *weather_features]
    )
    assert _external.index.max() < development.index.min()
    _predictions = {"Calendar baseline": predict_calendar_baseline(development, _external)}
    for _key, _model in fitted_models.items():
        _predictions[" · ".join(_key)] = predict_nonnegative(_model, _external[model_features[_key]])
    _errors = pd.DataFrame(_predictions, index=_external.index).sub(_external.hourly_rides, axis=0)
    assert np.isfinite(_errors.to_numpy()).all()
    _mae = _errors.abs().mean()
    backtest_scores = pd.DataFrame({
        "Hours": len(_external), "MAE": _mae, "RMSE": _errors.pow(2).mean().pow(0.5),
        "Mean signed error": _errors.mean(),
        "MAE reduction vs baseline (%)": 100 * (1 - _mae / _mae["Calendar baseline"]),
    }).rename_axis("Model").reset_index()
    return (backtest_scores,)


@app.cell
def _(backtest_scores, holdout_scores, mo, preferred_label):
    _result = backtest_scores.set_index("Model").loc[preferred_label]
    _primary = holdout_scores.set_index("Model").loc[preferred_label]
    mo.vstack([
        mo.md(f"""
        ### Does the 2024 model transfer to fall 2023?

        We applied the four models and weekly baseline fitted on January–September
        2024 to October–December 2023. All 92 daily ride totals reconciled with the
        hourly counts after accounting for the repeated clock hour. Of 2,209 elapsed
        hours, two had ambiguous ride counts and five lacked earlier weather.
        September observations supply the two-hour lookback at the October boundary.

        The selected weather forest averaged **{_result['MAE']:,.1f} rides per hour**
        in absolute error across **{int(_result['Hours']):,} hours**, compared with
        **{_primary['MAE']:,.1f}** on the forward 2024 test. Its mean signed error
        (predicted minus observed) was **{_result['Mean signed error']:+,.1f}** in 2023
        and **{_primary['Mean signed error']:+,.1f}** in 2024. The earlier quarter
        checks transfer across years in the same season. Its results played no role
        in training or model selection.
        """),
        mo.ui.table(backtest_scores.round(1), selection=None, pagination=False),
    ])
    return


@app.cell
def _(backtest_scores, holdout_scores, mo, preferred_label):
    _scores = holdout_scores.set_index("Model")
    _forest = _scores.loc[preferred_label, "MAE"]
    _baseline = _scores.loc["Calendar baseline", "MAE"]
    _earlier = backtest_scores.set_index("Model").loc[preferred_label]
    mo.md(f"""
    ## Summary of findings

    How many Citi Bike trips will start across New York City in the next hour?
    We trained a model on January through September 2024, then tested it on the
    last three months of the year. A simple benchmark used the average number of
    trips for the same weekday and hour. Its predictions were off by
    **{_baseline:,.0f} rides per hour** on average. A random forest using the
    calendar and recent Central Park weather brought that error down to
    **{_forest:,.0f}**, a **{100 * (1 - _forest / _baseline):.0f}% reduction**.

    The hour and weekday mattered most. Of the two weather inputs, scrambling
    earlier temperatures hurt predictions more than scrambling earlier rainfall.
    Temperature may also carry seasonal information because the training data
    ended in September. On November 26, the earlier
    report showed dry weather, but rain arrived during the morning commute and
    far fewer trips started than the model predicted.

    Applied unchanged to the same three months of 2023, the forest missed by
    **{_earlier['MAE']:,.0f} rides per hour** on average. It beat the weekly benchmark in
    both years, although it tended to predict too few trips in 2024 and too many
    in 2023. Both tests cover autumn and early winter. Performance during spring
    and summer remains an open question.
    """)
    return


@app.cell
def _(development, np, predict_calendar_baseline, validation_splits):
    # Match each chronological fold's sample sizes, drawing across Jan–Sep.
    _rng = np.random.default_rng(618)
    _errors = []
    for _train, _valid in validation_splits:
        _order = _rng.permutation(len(development))
        _training = development.iloc[_order[:len(_train)]]
        _validation = development.iloc[_order[len(_train):len(_train) + len(_valid)]]
        _estimate = predict_calendar_baseline(_training, _validation)
        _errors.append((_estimate - _validation["hourly_rides"]).abs().mean())
    shuffled_baseline_mae = np.mean(_errors)
    return (shuffled_baseline_mae,)


@app.cell
def _(baseline_cv, mo, model_cv_grid, shuffled_baseline_mae, weather_comparison_q4):
    _forward = baseline_cv["MAE"].mean()
    _weather = weather_comparison_q4.set_index("Model").loc["Random forest"]
    _forest_grid = model_cv_grid.loc[
        model_cv_grid["Model"].eq("Random forest")
        & model_cv_grid["Inputs"].eq("Calendar + weather")
    ].set_index("Settings")["Mean MAE"]
    _one = _forest_grid["depth=unlimited, min leaf=1"]
    _fifteen = _forest_grid["depth=unlimited, min leaf=15"]
    mo.md(f"""
    ## Decision log

    ### 1. Validate on later months

    **Decision** · Train on earlier months and score the next two months, leaving a 24-hour gap.

    **Alternative** · Randomly draw disjoint training and validation hours from January–September, matching each chronological fold's sample sizes.

    **Evidence** · The weekly baseline averaged {_forward:,.1f} rides per hour of absolute error when predicting later months. It averaged {shuffled_baseline_mae:,.1f} across three shuffled splits.

    **Consequence (run)** · Shuffling changed the estimated error by {abs(_forward - shuffled_baseline_mae):,.1f} rides per hour. The random splits let later months inform predictions for earlier ones. We used the chronological scores to choose the forecast model.

    ### 2. Include weather observed two hours earlier

    **Decision** · Give the forest the recent Central Park temperature and precipitation alongside its calendar inputs.

    **Alternative** · Fit a forest using only calendar inputs, holding the tree settings and training hours fixed.

    **Evidence** · Across the same 2024 test hours, the calendar-only forest averaged {_weather['Calendar MAE']:,.1f} rides per hour of absolute error. Adding weather reduced this to {_weather['With weather MAE']:,.1f}.

    **Consequence (run)** · Adding both fields reduced MAE by {_weather['MAE reduction']:,.1f} rides per hour for this forest. We kept them both. The calendar forest struggled in months absent from training, and temperature may have helped it recover seasonal patterns. Ridge's smaller gain illustrates how strongly the estimate depends on the calendar model.

    ### 3. Choose the forest's minimum leaf size

    **Decision** · Allow leaves containing a single training observation in the 200-tree weather forest.

    **Alternative** · Require at least 15 observations per leaf to smooth predictions. Both versions allow unlimited tree depth.

    **Evidence** · Across the three chronological development folds, mean absolute error was {_one:,.1f} rides per hour with a minimum of one observation and {_fifteen:,.1f} with a minimum of 15.

    **Consequence (run)** · Requiring larger leaves increased validation error by {_fifteen - _one:,.1f} rides per hour. We kept the one-observation minimum for both quarterly tests.
    """)
    return


@app.cell(hide_code=True)
def _(BytesIO, pd, sha256):
    from base64 import b64decode
    from lzma import decompress

    # Losslessly compressed CSV extracts from the two processed hourly tables.
    _inputs = {
        "2024": (
            "c407e8a31e1ca65f36bb1807a6a20c91c71421951bf1198371fa4ee78c9da2e9",
            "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",
        ),
        "2023_q4": (
            "7f04fee8a9f1881f914e348c8e21bdcc85238640e3bd2a67670ce95705238c38",
            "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",
        ),
    }

    def load_hourly_input(period):
        digest, encoded = _inputs[period]
        payload = decompress(b64decode(encoded))
        if sha256(payload).hexdigest() != digest:
            raise ValueError(f"Hourly input checksum failed for {period}")
        return pd.read_csv(BytesIO(payload), dtype={"is_rainy": "boolean"}), digest

    return (load_hourly_input,)


if __name__ == "__main__":
    app.run()
