"""Cover image for the dev.to article: python charts/make_cover.py (from the project folder)."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from src.load import load_neighborhoods

BG, ACCENT, WHITE, GRAY = '#0f172a', '#38bdf8', '#f8fafc', '#94a3b8'
fm.fontManager.addfont('/System/Library/Fonts/HelveticaNeue.ttc')
plt.rcParams['font.family'] = 'Helvetica Neue'

flats = pd.read_parquet('data/processed/flats.parquet').sort_values('unitprice')
hoods = load_neighborhoods()
# sequential, one hue: dark slate-blue -> sky -> near white (light = expensive on a dark surface)
cmap = LinearSegmentedColormap.from_list('sky', ['#1e3a5f', '#0284c7', '#38bdf8', '#e0f2fe'])

fig = plt.figure(figsize=(10, 4.2), dpi=200, facecolor=BG)
ax = fig.add_axes([0.53, 0.0, 0.47, 1.0], facecolor=BG)
for rings in hoods.rings:
    for r in rings:
        ax.plot(r[:, 0], r[:, 1], color='#334155', lw=0.35, zorder=1)
v = flats.unitprice.clip(*flats.unitprice.quantile([0.03, 0.97]))
ax.scatter(flats.longitude, flats.latitude, c=v, cmap=cmap, s=0.6, lw=0, zorder=2)
ax.set_aspect(1 / np.cos(np.radians(40.42)))
x0, x1 = flats.longitude.quantile([0.003, 0.997]); y0, y1 = flats.latitude.quantile([0.003, 0.997])
ax.set_xlim(x0 - 0.01, x1 + 0.01); ax.set_ylim(y0 - 0.005, y1 + 0.005)
ax.axis('off')

fig.text(0.058, 0.735, '62,000 FLATS · ONE QUESTION', color=ACCENT, fontsize=11.5, fontweight='bold')
fig.text(0.055, 0.60, 'Neural Network', color=WHITE, fontsize=34, fontweight='bold', va='center')
fig.text(0.055, 0.455, 'vs XGBoost', color=WHITE, fontsize=34, fontweight='bold', va='center')
fig.text(0.058, 0.30, 'which predicts Madrid flat prices better?', color=GRAY, fontsize=15)
fig.text(0.058, 0.10, 'each dot is a flat · brighter = higher €/m²', color='#64748b', fontsize=9)
fig.savefig('charts/cover.png', facecolor=BG)
