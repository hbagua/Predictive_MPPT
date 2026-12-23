#!/usr/bin/env python3
"""Prepare the environmental input data used by pv_adaptive_mpc.py.

Source (no network access is needed):
  TMY3 file 723170TYA.CSV (Greensboro Piedmont Triad Intl, NC, USA; USAF 723170)
  shipped inside the pvlib package (pvlib/data/723170TYA.CSV).

IMPORTANT nature of the data
  * TMY3 is a *typical meteorological year* assembled from 1991-2005 records.
    It is hourly, and it is NOT a continuous measured time series of one year.
    The per-variable source flags are copied to the output so that the share of
    each flag value can be inspected.  The meaning of the flags is defined in
    the TMY3 user manual and is not interpreted here.
  * The data have a 1 h resolution.  Nothing here creates sub-hour dynamics.
    Converter-scale replay of these data (Scenario F) is a time-compressed
    stress replay of hourly values, not an observation of fast irradiance.

Outputs (written to --out, default ./data/processed):
  tmy3_poa.csv          hourly G_poa [W/m^2], T_cell [degC], T_amb, wind, flags
  dataset_provenance.json  identifiers, versions, units, missing-data handling

Usage:  python prepare_dataset.py --out data/processed
"""
import argparse
import datetime as dt
import json
import os

import numpy as np
import pandas as pd
import pvlib

TILT_DEG = 36.0        # fixed tilt ~ site latitude (assumption, documented)
AZIMUTH_DEG = 180.0    # south-facing
ALBEDO = 0.2           # default ground albedo (assumption)


def load_tmy3():
    path = os.path.join(os.path.dirname(pvlib.__file__), "data", "723170TYA.CSV")
    data, meta = pvlib.iotools.read_tmy3(path, coerce_year=2001, map_variables=True)
    return path, data, meta


def build_table(data, meta):
    lat, lon = meta["latitude"], meta["longitude"]
    # TMY3 timestamps mark the END of the hour; shift to mid-hour for solar geometry.
    idx = data.index - pd.Timedelta(minutes=30)
    solpos = pvlib.solarposition.get_solarposition(idx, lat, lon)
    solpos.index = data.index
    poa = pvlib.irradiance.get_total_irradiance(
        TILT_DEG, AZIMUTH_DEG,
        solpos["apparent_zenith"], solpos["azimuth"],
        dni=data["dni"], ghi=data["ghi"], dhi=data["dhi"],
        dni_extra=data["dni_extra"], albedo=ALBEDO, model="haydavies")
    g_poa = poa["poa_global"].fillna(0.0).clip(lower=0.0)
    # Only ambient temperature and wind are available -> Faiman cell-temperature model
    # (pvlib default coefficients u0=25 W/m^2K, u1=6.84 W s/m^3K); this is a model
    # assumption, not a measurement of module temperature.
    t_amb = data["temp_air"]
    wind = data["wind_speed"]
    t_cell = pvlib.temperature.faiman(g_poa, t_amb, wind)
    out = pd.DataFrame({
        "G_poa_Wm2": g_poa, "T_cell_C": t_cell, "T_amb_C": t_amb,
        "wind_ms": wind, "ghi_Wm2": data["ghi"], "dni_Wm2": data["dni"],
        "dhi_Wm2": data["dhi"],
        "GHI_source_flag": data["GHI source"], "DNI_source_flag": data["DNI source"],
        "DHI_source_flag": data["DHI source"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path, data, meta = load_tmy3()
    n_missing = int(data[["ghi", "dni", "dhi", "temp_air", "wind_speed"]].isna().sum().sum())
    tab = build_table(data, meta)
    tab.to_csv(os.path.join(args.out, "tmy3_poa.csv"), index_label="timestamp")
    prov = {
        "dataset": "TMY3 723170TYA.CSV (Greensboro Piedmont Triad Intl, NC)",
        "file_in_package": path,
        "pvlib_version": pvlib.__version__,
        "pandas_version": pd.__version__, "numpy_version": np.__version__,
        "retrieved_via": "pvlib.iotools.read_tmy3 (local package data; no download)",
        "processing_date": dt.date.today().isoformat(),
        "latitude": meta["latitude"], "longitude": meta["longitude"],
        "tz_offset_h": meta["TZ"], "n_rows": int(len(tab)), "resolution": "1 h",
        "nature": "typical meteorological year (composite), hourly; NOT a continuous measurement record",
        "n_missing_input_values": n_missing,
        "missing_data_handling": "POA irradiance NaN -> 0 W/m^2, clipped at >= 0",
        "transposition": {"model": "haydavies", "tilt_deg": TILT_DEG,
                          "azimuth_deg": AZIMUTH_DEG, "albedo": ALBEDO},
        "cell_temperature_model": "pvlib.temperature.faiman (default u0, u1); from T_amb and wind",
        "units": {"G_poa_Wm2": "W/m^2", "T_cell_C": "degC", "T_amb_C": "degC", "wind_ms": "m/s"},
        "flag_counts": {c: tab[c].value_counts().to_dict() for c in
                        ["GHI_source_flag", "DNI_source_flag", "DHI_source_flag"]},
        "G_poa_max_Wm2": float(tab["G_poa_Wm2"].max()),
        "T_cell_range_C": [float(tab["T_cell_C"].min()), float(tab["T_cell_C"].max())],
    }
    with open(os.path.join(args.out, "dataset_provenance.json"), "w") as f:
        json.dump(prov, f, indent=2, default=str)
    print(json.dumps(prov, indent=2, default=str))


if __name__ == "__main__":
    main()
