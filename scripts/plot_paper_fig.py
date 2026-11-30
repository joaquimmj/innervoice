"""Figure 1 of the paper: gain vs zero-shot as a function of calibration minutes, 8 never-seen subjects, 50 words.
Numbers: reports/phase3.md, tables 1c and controls (results/phase3_alignment_v1 and _v2; 3 seeds, 95 % bootstrap CI
over subjects). Run: python scripts/plot_paper_fig.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

mins = [5, 10, 20]
rows = {  # name: (means, lows, highs)
    "Ridge alignment (no labels)": ([3.59, 4.32, 5.94], [1.67, 2.19, 3.83], [5.60, 6.76, 8.13]),
    "Supervised fine-tune": ([2.01, 4.41, 5.37], [0.57, 2.86, 3.48], [3.52, 5.94, 7.16]),
    "Alignment, then fine-tune": ([1.69, 4.95, 6.96], [-0.65, 2.26, 4.89], [3.92, 7.63, 8.82]),
    "Same map, random pairing": ([-4.15, -3.73, -2.07], [-5.59, -5.61, -3.40], [-2.80, -1.97, -0.92]),
    "Covariance matching only": ([-0.47, -0.13, 0.18], [-1.54, -1.11, -0.78], [0.70, 0.79, 1.17]),
}
style = {"Ridge alignment (no labels)": ("C0", "o", "-"), "Supervised fine-tune": ("C1", "s", "-"),
         "Alignment, then fine-tune": ("C2", "^", "-"), "Same map, random pairing": ("C3", "v", "--"),
         "Covariance matching only": ("0.5", "D", ":")}
fig, ax = plt.subplots(figsize=(5.6, 4.2))
for i, (name, (m, lo, hi)) in enumerate(rows.items()):
    c, mk, ls = style[name]
    x = [v + (i - 2) * 0.25 for v in mins]
    ax.errorbar(x, m, yerr=[[a - b for a, b in zip(m, lo)], [b - a for a, b in zip(m, hi)]],
                color=c, marker=mk, ls=ls, capsize=2, lw=1.4, ms=4.5, label=name)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(mins)
ax.set_xlabel("Calibration minutes of the new subject (recording A)")
ax.set_ylabel("Gain vs zero-shot (points)")
ax.set_title("Balanced top-10 accuracy, 50 words, 8 never-seen subjects", fontsize=9)
ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("drafts/paper/fig/calibration.pdf")
print("saved")
