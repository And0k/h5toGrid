"""Exploration notebook — spectral tuning on a preview window.

Scientist-editable prototyping, and deliberately **not** the workbench: this is a scratchpad
for trying a filter or a spectrum against a real window, while `notebooks/workbench.py` stays
the single canonical UI. It is a plain ``.py`` file, opened with

    pixi run -e mult marimo edit oceano/mult/notebooks/explore.py

rather than served by a route — there is no second web runtime any more.

Each cell is a function decorated with ``@app.cell``; marimo's reactivity means editing a
parameter re-runs only what depends on it.
"""

import marimo

__generated_with = "0.25.0"
app = marimo.App()


@app.cell
def _():
    import numpy as np
    import panel as pn
    from scipy import signal

    return np, pn, signal


@app.cell
def _(pn):
    pn.extension("spectral", sizing_mode="stretch_width")


@app.cell
def _(np):
    # A stand-in signal: replace with a real window from mult.preview.preview().
    t = np.arange(0, 60, 0.1)
    signal_clean = np.sin(2 * np.pi * 0.35 * t) + 0.4 * np.sin(2 * np.pi * 1.7 * t)
    return signal_clean, t


@app.cell
def _(np, signal_clean):
    # Welch PSD — the same estimator used for the real spectral features.
    freqs, psd = signal.welch(signal_clean, fs=10.0, nperseg=256)
    peak = freqs[np.argmax(psd)]
    return freqs, peak, psd


@app.cell
def _(freqs, peak, psd, pn):
    return pn.pane.Matplotlib(_fig := _make_psd_fig(freqs, psd, peak), tight=False)


def _make_psd_fig(freqs, psd, peak):
    """PSD with the dominant peak marked — the first thing a tuning session reads."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(freqs, psd)
    ax.axvline(peak, color="red", ls="--", label=f"peak {peak:.2f} Hz")
    ax.set_xlabel("Frequency, Hz")
    ax.set_ylabel("PSD")
    ax.legend()
    return fig


if __name__ == "__main__":
    app.run()
