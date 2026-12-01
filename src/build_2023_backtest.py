"""Rebuild the external test from the official 2023 annual ZIP and January 2024 ZIP.

Place 2023-citibike-tripdata.zip in data/raw/citibike (see M3 plan §5.2),
then run python src/build_2023_backtest.py from the project environment.
"""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd

from fetch_hourly_weather import build_lcd
from pipeline import (PROCESSED, RAW_BIKE, RAW_WEATHER, aggregate_trips, build_hourly,
                      download_month, reconcile_with_daily)
from validate_hourly import build


def main():
    annual = RAW_BIKE / "2023-citibike-tripdata.zip"
    with TemporaryDirectory() as temp, ZipFile(annual) as outer:
        archives = []
        for month in range(9, 13):
            name = f"2023{month:02d}-citibike-tripdata.zip"
            member = f"2023-citibike-tripdata/{name}"
            target = Path(temp) / name
            with outer.open(member) as source, target.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            archives.append(target)
        archives.append(download_month(1, 2024))
        daily, _, inventory, _, parts = aggregate_trips(
            archives, hourly=True, study_start=pd.Timestamp("2023-10-01"),
            study_end=pd.Timestamp("2023-12-31"), repeat_hour=pd.Timestamp("2023-11-05 01:00"),
        )
    bike, dst = build_hourly(parts, (10, 11, 12), year=2023)
    recon = reconcile_with_daily(bike, parts, daily)
    assert len(recon) == 92 and recon["difference"].eq(0).all()
    assert len(bike) == bike.hour_start_utc.nunique() == 2209
    assert bike.date_local.eq("2023-11-05").sum() == 25
    assert bike.hourly_rides.isna().sum() == 2
    assert (bike.member_rides + bike.casual_rides).equals(bike.hourly_rides)
    utc = bike.hour_start_utc
    padded = pd.date_range(utc.min() - pd.Timedelta(hours=2), utc.max(), freq="h")
    weather, weather_audit = build_lcd(RAW_WEATHER / "noaa_lcd_2023_q4.csv",
                                      pd.DataFrame({"hour_start_utc": padded}))
    table, source, _ = build(bike, weather)
    assert source == "noaa_lcd" and table["_merge"].eq("both").all()
    lag = weather.set_index("hour_start_utc").reindex(utc - pd.Timedelta(hours=2))
    table["lagged_temperature_c"] = lag.lcd_temp_c.to_numpy()
    table["lagged_precipitation_mm"] = lag.lcd_precip_mm.to_numpy()
    cols = ["hour_start_utc", "hourly_rides", "dst_flag", "temperature_c", "precipitation_mm",
            "is_rainy", "weather_source", "lagged_temperature_c", "lagged_precipitation_mm"]
    eligible = table[["hourly_rides", *cols[-2:]]].notna().all(axis=1)
    coverage = table.assign(eligible=eligible, missing_target=table.hourly_rides.isna(),
                            missing_lag=table[cols[-2:]].isna().any(axis=1)).groupby("month").agg(
        hours=("eligible", "size"), eligible=("eligible", "sum"),
        missing_target=("missing_target", "sum"), missing_lag=("missing_lag", "sum"))
    audit = {"archives": inventory.groupby("archive")[["raw_rows", "kept_rows"]].sum().to_dict("index"),
             "daily_totals_reconciled": len(recon), "dst": dst.iloc[0].to_dict(),
             "weather_including_two_lookback_hours": weather_audit,
             "monthly_coverage": coverage.to_dict("index")}
    table[cols].to_csv(PROCESSED / "hourly_bike_weather_2023_q4.csv", index=False)
    (PROCESSED / "backtest_2023_q4_audit.json").write_text(json.dumps(audit, indent=2, default=int) + "\n")
    print(coverage)


if __name__ == "__main__":
    main()
