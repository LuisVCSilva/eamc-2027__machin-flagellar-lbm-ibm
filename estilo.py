from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "figures_article"
CFG = json.loads((BASE / "exp_1.json").read_text())
BLUE, ORANGE = "#155c83", "#ac501f"
WIDTH = 5.42  
plt.rcParams.update({"figure.figsize": (WIDTH, 2.05), "figure.constrained_layout.use": True,
                     "font.family": "DejaVu Sans", "font.size": 8.5, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": .16,
                     "lines.linewidth": 1.55, "legend.frameon": False,
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, "#217554", "#594380"]),
                     "pdf.fonttype": 42})

def save(fig, number):
    OUT.mkdir(exist_ok=True)
    for suffix in ["pdf", "png"]:
        fig.savefig(OUT / f"F{number}.{suffix}", dpi=300)
    plt.close(fig)
