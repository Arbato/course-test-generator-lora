"""График траектории validation loss для трёх экспериментов LoRA (Рисунок 3.1).

Чёрно-белая версия — кривые различаются стилем линии и формой маркера,
без цветовой кодировки. Требование оформления ВКР ИТМО.
"""

import matplotlib.pyplot as plt

iters_full = [1, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275,
              300, 325, 350, 375, 400]
v2 = [1.311, 1.168, 0.749, 0.700, 0.700, 0.691, 0.691, 0.691, 0.722,
      0.699, 0.698, 0.699, 0.678, 0.688, 0.699, 0.656, 0.680]
a = [1.311, 0.766, 0.739, 0.689, 0.702, 0.681, 0.685, 0.681, 0.711,
     0.662, 0.657, 0.705, 0.697, 0.690, 0.695, 0.651, 0.683]
b_full_iters = iters_full + [450, 500]
b = [1.311, 1.035, 0.741, 0.701, 0.698, 0.693, 0.689, 0.689, 0.721,
     0.687, 0.693, 0.693, 0.685, 0.681, 0.690, 0.660, 0.684, 0.667, 0.685]

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(iters_full, v2, color="black", linestyle="-",  marker="o",
        markerfacecolor="white", markeredgecolor="black", linewidth=1.4,
        label="v2 (rank=8)")
ax.plot(iters_full, a,  color="black", linestyle="--", marker="s",
        markerfacecolor="black", markeredgecolor="black", linewidth=1.4,
        label="A (rank=16)")
ax.plot(b_full_iters, b, color="black", linestyle=":",  marker="^",
        markerfacecolor="grey",  markeredgecolor="black", linewidth=1.4,
        label="B (rank=8 + dropout=0,05)")

for x, y in [(375, 0.656), (375, 0.651), (375, 0.660)]:
    ax.scatter([x], [y], s=160, facecolors="none", edgecolors="black",
               linewidths=1.6, zorder=5)

ax.set_xlabel("Итерация")
ax.set_ylabel("Validation loss")
ax.set_xlim(0, 510)
ax.set_ylim(0.6, 1.35)
ax.grid(color="grey", alpha=0.35, linestyle="--", linewidth=0.5)
ax.legend(loc="upper right", frameon=True, edgecolor="black")
ax.set_title("Траектория validation loss по итерациям")

for spine in ax.spines.values():
    spine.set_color("black")

plt.tight_layout()
plt.savefig("val_loss_trajectory.png", dpi=200)
plt.savefig("val_loss_trajectory.pdf")
print("Сохранено: val_loss_trajectory.png и val_loss_trajectory.pdf")
