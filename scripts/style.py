"""The look shared by figures 1-4: font, colours, grid and axis lines."""
import matplotlib.pyplot as plt

INK, MUTED, GRID, SPINE, SURF = "#191919", "#666666", "#e6e6e6", "#bbbbbb", "#ffffff"
BLUES = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]      # similarity to the training data or the series, low to high
DPI = 200


def apply(size=11):
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": size,
                         "axes.spines.top": False, "axes.spines.right": False})


def clean(ax, grid="y"):
    """Light grid behind the data, grey axis lines on the left and bottom, no tick marks."""
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SPINE)
