"""Transferable Rb D2 piezo-voltage -> laser-frequency calibration.

Calibration developed from NewFile11.csv - NewFile12.csv. Four measured
broad-minimum piezo positions were paired with MODEL-CORRECTED theoretical
frequencies (assumed T=298 K and literature hyperfine strengths).

Between the four anchors: PCHIP INTERPOLATION.
Outside the four anchors: the same PCHIP polynomials are EXTRAPOLATED.
Extrapolation is an estimate, NOT an additional calibration measurement.

Dependencies: numpy, scipy; matplotlib only if used from the command line.

Import usage (in another Python script):

    from rb_frequency_calibration_extended import voltage_to_frequency, region
    freq_ghz = voltage_to_frequency(piezo_volts)
    freq_from_first_dip_ghz = voltage_to_frequency(piezo_volts, relative=True)
    flags = region(piezo_volts)  # 'interpolated', 'extrapolated_low/high'

Command-line usage for oscilloscope CSVs with 2 header rows,
CH1=photodiode, CH2=piezo:

    python rb_frequency_calibration_extended.py NewFile13.csv

Outputs two files next to the input: *_frequency_calibrated.csv and *.png.
Run from anywhere; source and output paths are resolved correctly.

For data with other layouts use --skiprows, --signal-col, --piezo-col.
Use --raw-piezo to disable fitting a linear CH2 voltage ramp.

CAUTION: This calibration is valid for other scans only if the tuning relation
has not changed (laser offset/drift, piezo hysteresis, scan direction, etc.).
A separate scan cannot be made absolutely accurate just by extrapolating.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import csv

import numpy as np
from scipy.interpolate import PchipInterpolator

# Four model-corrected theoretical reference frequencies, in increasing
# PIEZO voltage order (decreasing optical frequency).
PIEZO_ANCHORS_V = np.array([
    -0.16641963941,  # 87Rb F=1
    -0.03199035057,  # 85Rb F=2
    +0.07715820634,  # 85Rb F=3
    +0.11648378934,  # 87Rb F=2 (first broad dip, lowest frequency)
])
FREQUENCY_ANCHORS_GHZ = np.array([
    384234.57864344981,
    384232.10393040103,
    384229.19620963192,
    384228.06045856804,
])
ANCHOR_NAMES = (
    "87Rb F=1", "85Rb F=2", "85Rb F=3", "87Rb F=2",
)
FIRST_DIP_GHZ = float(FREQUENCY_ANCHORS_GHZ[-1])

# Voltage limits of the original full 1200-sample scan's reconstructed ramp.
# NOT fitted reference points and NOT guaranteed-valid extrapolation limits.
ORIGINAL_SCAN_RANGE_V = (-0.2494849014709964, +0.2316515681376632)

# Scipy's piecewise cubic PCHIP is deliberately extrapolated here to match
# the most recent fine-structure analysis (NewFile13).
_CALIBRATION = PchipInterpolator(
    PIEZO_ANCHORS_V, FREQUENCY_ANCHORS_GHZ, extrapolate=True
)


def voltage_to_frequency(piezo_voltage_v, relative=False):
    """Convert piezo voltage to GHz (absolute or relative to first broad dip).

    Accepts a scalar or a numpy/list array, returns an analogous value.
    Extrapolates beyond anchors WITHOUT silently clipping the spectrum.
    Use region() to identify extrapolated points.
    """
    v = np.asarray(piezo_voltage_v, dtype=float)
    if np.any(~np.isfinite(v)):
        raise ValueError("All piezo voltages must be finite numbers.")
    frequency = _CALIBRATION(v)
    if relative:
        frequency = frequency - FIRST_DIP_GHZ
    return float(frequency) if v.ndim == 0 else frequency


def region(piezo_voltage_v):
    """Classify each voltage: interpolated, extrapolated_low, extrapolated_high."""
    v = np.asarray(piezo_voltage_v, dtype=float)
    result = np.where(
        v < PIEZO_ANCHORS_V[0], "extrapolated_low",
        np.where(v > PIEZO_ANCHORS_V[-1], "extrapolated_high", "interpolated")
    )
    return str(result.item()) if v.ndim == 0 else result


def calibration_slope(piezo_voltage_v):
    """Local slope d(frequency in GHz)/d(piezo voltage in V)."""
    return _CALIBRATION.derivative()(piezo_voltage_v)


def calibrate_scope_file(filename, skiprows=2, signal_col=1,
                         piezo_col=2, fit_ramp=True, make_plot=True):
    """Calibrate CH1/CH2 oscilloscope data, write a calibrated CSV and PNG.

    This assumes each data row corresponds to a common acquisition index.
    Default fit_ramp=True reproduces the linear CH2 ramp reconstruction
    used to calculate the original four voltage anchors.
    """
    path = Path(filename).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist: {path}")
    data = np.loadtxt(path, delimiter=",", skiprows=skiprows,
                      usecols=(signal_col, piezo_col), ndmin=2)
    if data.shape[0] < 4:
        raise ValueError("Too few rows to calibrate.")
    signal, piezo_raw = data[:, 0], data[:, 1]
    if not np.all(np.isfinite(data)):
        raise ValueError("CSV contains missing/nonfinite signal or piezo voltages.")
    sample = np.arange(len(signal))
    piezo_used = (np.polyval(np.polyfit(sample, piezo_raw, 1), sample)
                  if fit_ramp else piezo_raw)
    freq = voltage_to_frequency(piezo_used)
    relative = freq - FIRST_DIP_GHZ
    flags = region(piezo_used)
    original_range = ((piezo_used >= ORIGINAL_SCAN_RANGE_V[0]) &
                      (piezo_used <= ORIGINAL_SCAN_RANGE_V[1]))

    output_csv = path.with_name(path.stem + "_frequency_calibrated.csv")
    with output_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("index", "photodiode_V", "piezo_raw_V", "piezo_used_V",
                         "frequency_absolute_GHz", "frequency_from_first_dip_GHz",
                         "calibration_region", "inside_original_scan_voltage_range"))
        for row in zip(sample, signal, piezo_raw, piezo_used, freq,
                       relative, flags, original_range):
            writer.writerow(row)

    output_plot = None
    if make_plot:
        import matplotlib.pyplot as plt
        # Correct visual order even for decreasing scan voltage.
        sort_idx = np.argsort(relative)
        xx, yy, ff = relative[sort_idx], signal[sort_idx], flags[sort_idx]
        interp = ff == "interpolated"
        extrap = ~interp
        fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
        ax.plot(np.where(interp, xx, np.nan), yy, color="tab:blue", lw=1.5,
                label="PCHIP interpolation")
        ax.plot(np.where(extrap, xx, np.nan), yy, color="lightskyblue", lw=1.5,
                label="Extrapolated region")
        # The disconnected segments above are intentional: distinguish by status.
        for bound in PIEZO_ANCHORS_V[[0, -1]]:
            ax.axvline(voltage_to_frequency(bound, relative=True), color="0.4",
                       ls="--", alpha=0.7)
        ax.set(xlabel=f"Frequency (GHz from {FIRST_DIP_GHZ/1000:.9f} THz)",
               ylabel="Photodiode voltage (V)",
               title=f"{path.name}: frequency calibration with PCHIP")
        ax.grid(alpha=0.22)
        ax.legend(loc="best")
        output_plot = path.with_name(path.stem + "_frequency_calibrated.png")
        fig.savefig(output_plot, dpi=220)
        plt.close(fig)

    print(f"Calibrated {len(sample)} samples: {path.name}")
    print(f"Piezo voltage: {piezo_used.min():+.6f} .. {piezo_used.max():+.6f} V")
    print(f"Frequency from first dip: {relative.min():+.4f} .. {relative.max():+.4f} GHz")
    print(f"Interpolated: {np.mean(flags == 'interpolated'):.1%} of points")
    if np.any(flags != "interpolated"):
        print("WARNING: Some frequencies are extrapolated outside four reference dips.")
    if np.any(~original_range):
        print("STRONG WARNING: Some piezo voltages are even outside the original full scan.")
    print(f"Saved: {output_csv}")
    if output_plot is not None:
        print(f"Saved: {output_plot}")
    return output_csv, output_plot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", help="oscilloscope CSV to convert")
    parser.add_argument("--skiprows", type=int, default=2)
    parser.add_argument("--signal-col", type=int, default=1)
    parser.add_argument("--piezo-col", type=int, default=2)
    parser.add_argument("--raw-piezo", action="store_true",
                        help="use raw CH2 samples, no linear voltage-ramp fit")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    calibrate_scope_file(args.csv_file, skiprows=args.skiprows,
                         signal_col=args.signal_col, piezo_col=args.piezo_col,
                         fit_ramp=not args.raw_piezo, make_plot=not args.no_plot)


if __name__ == "__main__":
    main()
