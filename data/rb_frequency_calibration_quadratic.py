"""Standalone quadratic Rb D2 piezo-voltage -> frequency calibration.

This is the quadratic replacement for the four-point PCHIP calibration.
The four measured broad-dip voltages were paired with MODEL-CORRECTED
literature frequencies (three overlapping hyperfine Gaussians at 298 K).
A degree-2 least-squares polynomial is fitted to all four pairs.
Unlike PCHIP, a quadratic does NOT pass exactly through all four anchors.

The output spectrum is displayed as ONE continuous blue trace, using
absolute optical frequency (GHz) on the x-axis. Extrapolation is still
recorded explicitly in the exported CSV, but is not visually distinguished.
Outside the original full scan voltage span: even greater uncertainty.

Dependencies: numpy, matplotlib (for saved plots).

Command-line usage (two header rows, CH1=photodiode, CH2=piezo):

    python3 rb_frequency_calibration_quadratic.py NewFile13.csv

Saved beside NewFile13.csv:
    NewFile13_frequency_calibrated.csv
    NewFile13_frequency_calibrated.png

Import usage:

    from rb_frequency_calibration_quadratic import voltage_to_frequency, region
    frequency_ghz = voltage_to_frequency(piezo_volts)
    frequency_relative_ghz = voltage_to_frequency(piezo_volts, relative=True)
    slope_ghz_per_v = calibration_slope(piezo_volts)

For different CSV formats, see --help. Use --raw-piezo for a non-linear ramp.
CAUTION: Other scans may have frequency offsets caused by drift or hysteresis.
Extrapolation is not an independent frequency measurement.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import csv
import numpy as np

# EXACT four reference pairs from our existing rubidium frequency calibration,
# in increasing PIEZO-voltage order (decreasing optical frequency).
PIEZO_ANCHORS_V = np.array([
    -0.16641963941,  # 87Rb F=1
    -0.03199035057,  # 85Rb F=2
    +0.07715820634,  # 85Rb F=3
    +0.11648378934,  # 87Rb F=2
], dtype=float)
FREQUENCY_ANCHORS_GHZ = np.array([
    384234.57864344981,
    384232.10393040103,
    384229.19620963192,
    384228.06045856804,
], dtype=float)
ANCHOR_NAMES = ("87Rb F=1", "85Rb F=2", "85Rb F=3", "87Rb F=2")
FIRST_DIP_GHZ = float(FREQUENCY_ANCHORS_GHZ[-1])
ORIGINAL_SCAN_RANGE_V = (-0.2494849014709964, +0.2316515681376632)

# Fit SMALL relative frequencies for numerical precision.
# Formula: frequency_GHz(V) = FIRST_DIP_GHZ + a * V**2 + b * V + c
QUADRATIC_COEFFICIENTS = np.polyfit(
    PIEZO_ANCHORS_V, FREQUENCY_ANCHORS_GHZ - FIRST_DIP_GHZ, deg=2
)
_CALIBRATION_RELATIVE = np.poly1d(QUADRATIC_COEFFICIENTS)
_SLOPE = np.polyder(_CALIBRATION_RELATIVE)


def voltage_to_frequency(piezo_voltage_v, relative=False):
    """Quadratic calibration. Returns GHz; scalar or NumPy-compatible array."""
    v = np.asarray(piezo_voltage_v, dtype=float)
    if not np.all(np.isfinite(v)):
        raise ValueError("Piezo voltage values must all be finite.")
    ghz_rel = _CALIBRATION_RELATIVE(v)
    result = ghz_rel if relative else FIRST_DIP_GHZ + ghz_rel
    return float(result) if v.ndim == 0 else result


def region(piezo_voltage_v):
    """Label calibrated-in-range versus extrapolated piezo voltages."""
    v = np.asarray(piezo_voltage_v, dtype=float)
    labels = np.where(
        v < PIEZO_ANCHORS_V[0], "extrapolated_low",
        np.where(v > PIEZO_ANCHORS_V[-1], "extrapolated_high", "fitted_range")
    )
    return str(labels.item()) if v.ndim == 0 else labels


def calibration_slope(piezo_voltage_v):
    """d(nu)/dV in GHz/V for the quadratic model."""
    v = np.asarray(piezo_voltage_v, dtype=float)
    result = _SLOPE(v)
    return float(result) if v.ndim == 0 else result


def inverse_calibration_slope(piezo_voltage_v):
    """dV/d(nu) in V/GHz, where the tuning slope is nonzero."""
    return 1.0 / calibration_slope(piezo_voltage_v)


def calibrate_scope_file(filename, skiprows=2, signal_col=1,
                         piezo_col=2, fit_ramp=True, make_plot=True):
    """Read oscilloscope CSV, convert CH2 voltage to frequency, save CSV/PNG."""
    path = Path(filename).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist: {path}")

    data = np.loadtxt(path, delimiter=",", skiprows=skiprows,
                      usecols=(signal_col, piezo_col), ndmin=2)
    if data.shape[0] < 4:
        raise ValueError("At least four sample rows are required.")
    if not np.all(np.isfinite(data)):
        raise ValueError("CSV contains missing or nonfinite data.")

    photodiode, piezo_raw = data[:, 0], data[:, 1]
    sample = np.arange(len(photodiode))
    # Original calibration used a fitted linear CH2 voltage ramp. Do the
    # same for compatible oscilloscope scans by default.
    piezo_used = (np.polyval(np.polyfit(sample, piezo_raw, 1), sample)
                  if fit_ramp else piezo_raw)
    freq_abs = voltage_to_frequency(piezo_used)
    freq_rel = voltage_to_frequency(piezo_used, relative=True)
    flags = region(piezo_used)
    original_range = ((piezo_used >= ORIGINAL_SCAN_RANGE_V[0]) &
                      (piezo_used <= ORIGINAL_SCAN_RANGE_V[1]))

    output_csv = path.with_name(path.stem + "_frequency_calibrated.csv")
    with output_csv.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("index", "photodiode_V", "piezo_raw_V", "piezo_used_V",
                         "frequency_absolute_GHz", "frequency_from_first_dip_GHz",
                         "calibration_region", "inside_original_scan_voltage_range",
                         "calibration_model"))
        for row in zip(sample, photodiode, piezo_raw, piezo_used,
                       freq_abs, freq_rel, flags, original_range):
            writer.writerow((*row, "quadratic_least_squares"))

    output_plot = None
    if make_plot:
        import matplotlib.pyplot as plt

        # Match the requested Doppler-free spectrum style: ONE continuous
        # photodiode trace against ABSOLUTE optical frequency. The full scan
        # is displayed in the same color, even where we extrapolate the fit.
        # The CSV still records the extrapolation status for each data point.
        order = np.argsort(freq_abs)
        frequency_ghz = freq_abs[order]
        voltage_v = photodiode[order]

        fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
        ax.plot(frequency_ghz, voltage_v, color="#1565AC", lw=1.8,
                label="Photodiode voltage")
        ax.set(
            xlabel="Frequency (GHz)",
            ylabel="Photodiode voltage (V)",
            title=f"Doppler-free absorption spectrum: {path.stem}"
        )
        ax.grid(True, alpha=0.35)
        # Show tick values such as 384228.0 GHz, not +3.842e5 offset.
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.legend(loc="upper right")
        output_plot = path.with_name(path.stem + "_frequency_calibrated.png")
        fig.savefig(output_plot, dpi=220)
        plt.show(block=True)
        plt.close(fig)

    residuals_mhz = (voltage_to_frequency(PIEZO_ANCHORS_V)
                     - FREQUENCY_ANCHORS_GHZ) * 1000
    print(f"Calibrated {len(sample)} samples: {path.name}")
    print("Calibration model: quadratic least squares (four anchors)")
    print(f"Four-anchor RMSE: {np.sqrt(np.mean(residuals_mhz**2)):.2f} MHz")
    print(f"Piezo voltage range: {piezo_used.min():+.6f} .. {piezo_used.max():+.6f} V")
    print(f"Frequency from first dip: {freq_rel.min():+.4f} .. {freq_rel.max():+.4f} GHz")
    print(f"Points within four-anchor interval: {np.mean(flags == 'fitted_range'):.1%}")
    if np.any(flags != "fitted_range"):
        print("WARNING: Some frequencies lie in the extrapolated region.")
    if np.any(~original_range):
        print("WARNING: Some voltages lie outside the original full scan range.")
    print("Saved:", output_csv)
    if output_plot is not None:
        print("Saved:", output_plot)
    return output_csv, output_plot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", help="oscilloscope CSV to convert")
    parser.add_argument("--skiprows", type=int, default=2)
    parser.add_argument("--signal-col", type=int, default=1)
    parser.add_argument("--piezo-col", type=int, default=2)
    parser.add_argument("--raw-piezo", action="store_true", help="use raw CH2 voltage instead of a linearly fitted ramp")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    calibrate_scope_file(args.csv_file,
                         skiprows=args.skiprows, signal_col=args.signal_col,
                         piezo_col=args.piezo_col,
                         fit_ramp=not args.raw_piezo, make_plot=not args.no_plot)


if __name__ == "__main__":
    main()
