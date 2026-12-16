"""Grafico delle curve di loss (prima run, training completo, tuning).

Una linea per ogni colonna di loss della storia di `fit` ("train" e una per ogni loader
di validation), nell'ordine in cui compaiono. Colonne che non sono loss (epoca, lr,
secondi) non si disegnano.
"""

NOT_LOSS_COLUMNS = ("epoca", "lr", "secondi")
LINE_STYLES = (("#257de0", "-"), ("#f47230", "--"), ("#00b894", "-."), ("#6c5ce7", ":"))


def plot_history(history, path, title, subtitle, best_epoch=None):
    """Salva in `path` le curve di loss della storia; best_epoch, se dato, si segna con una linea."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.reporting.style import TEXT2, add_title, split_legend, style_axes

    columns = [k for k in history[0] if k not in NOT_LOSS_COLUMNS]
    if len(columns) > len(LINE_STYLES):
        raise ValueError(f"{len(columns)} curve ({columns}), il grafico ne gestisce al massimo {len(LINE_STYLES)}")
    epochs = [row["epoca"] for row in history]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for name, (color, style) in zip(columns, LINE_STYLES):
        ax.plot(epochs, [row[name] for row in history], color=color, ls=style, lw=1.8, marker="o", ms=3,
                label=name)
    if best_epoch is not None:
        ax.axvline(best_epoch, color=TEXT2, lw=1, ls=":", label=f"migliore (epoca {best_epoch})")
    style_axes(ax)
    ax.set_xlabel("epoca", color=TEXT2, fontsize=9)
    ax.set_ylabel("pinball loss (target normalizzati)", color=TEXT2, fontsize=9)
    split_legend(ax)
    add_title(fig, title, subtitle)
    fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(fig)
