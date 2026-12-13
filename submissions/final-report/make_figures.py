"""Make the data figures of the final report from the repository's data.

Run from the repository root:

    uv run python submissions/final-report/make_figures.py

Reads the training data (``training-data/``), the stored SVM runs
(``reports/svm/``) and nothing else, and writes PDF figures (and PNG copies
for a quick look) into ``submissions/final-report/figures/``. Paths are drawn
as the caster sees them, mirrored like the app's live view; every number is
computed from the stored, unmirrored positions by the shared library.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

from wand_core import normalize  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
TRAINING_DATA = ROOT / "training-data" / "gestures.parquet"
SVM_COARSE = ROOT / "reports/svm/exploration/20261212-194628-svm-coarse"
SVM_MODEL = ROOT / "reports/svm/training/svm-20261212-195143"

SPELLS = [
    "alohomora",
    "aparecum",
    "expelliarmus",
    "herbivicus",
    "reparo",
    "revelio",
    "silencio",
]
# Dataset author names to the names used in the report.
AUTHORS = {
    "Mrunal": "Mrunal",
    "Yuqi Yan": "Yuqi",
    "vamship": "Vamshi",
    "wen": "Xiaowen",
}
TEXT_WIDTH = 6.5  # inches, the report's text width
SEED = 7

# Path colors run from green (start) to red (end), as in the app.
PATH_MAP = LinearSegmentedColormap.from_list(
    "path", ["#28a050", "#e0b020", "#e03030"]
)
AUTHOR_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#8172B3"]
CURVE_COLORS = {
    "recognition_rate": "#2a9d4b",
    "missed_rate": "#4C72B0",
    "misrecognition_rate": "#8172B3",
    "backward_false_trigger_rate": "#d62728",
}

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    }
)


# --- Helpers ---------------------------------------------------------------


def save(figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / f"{name}.pdf")
    figure.savefig(OUT / f"{name}.png", dpi=160)
    plt.close(figure)
    print("wrote", name)


def view_xy(row) -> tuple[np.ndarray, np.ndarray]:
    """Positions in frame-heights as the caster sees them (mirrored)."""
    aspect = row.frameWidth / row.frameHeight
    x = (1.0 - np.asarray(row.rawX)) * aspect
    y = np.asarray(row.rawY)
    return x, y


def draw_path(axis, x, y, width=1.6, markers=True, alpha=1.0) -> None:
    """A path colored from start to end, start circle and end square."""
    points = np.column_stack([x, y])
    segments = np.stack([points[:-1], points[1:]], axis=1)
    lines = LineCollection(
        segments,
        cmap=PATH_MAP,
        norm=plt.Normalize(0, len(segments)),
        linewidth=width,
        alpha=alpha,
        capstyle="round",
    )
    lines.set_array(np.arange(len(segments)))
    axis.add_collection(lines)
    if markers:
        axis.plot(x[0], y[0], "o", ms=4, mfc="#28a050", mec="white", mew=0.6)
        axis.plot(
            x[-1], y[-1], "s", ms=3.6, mfc="#e03030", mec="white", mew=0.6
        )


def frame_box(axis, x, y, margin=0.12) -> None:
    """Square limits around the path; the vertical axis points down."""
    span = max(np.ptp(x), np.ptp(y), 0.05) * (1 + 2 * margin) / 2
    cx, cy = (x.max() + x.min()) / 2, (y.max() + y.min()) / 2
    axis.set_xlim(cx - span, cx + span)
    axis.set_ylim(cy + span, cy - span)
    axis.set_aspect("equal")


def bare(axis) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def load() -> pd.DataFrame:
    return pd.read_parquet(TRAINING_DATA)


# --- Figures ---------------------------------------------------------------


def spell_gallery(table: pd.DataFrame) -> None:
    """Real samples of every spell, one row per spell, and an overlay."""
    rng = np.random.default_rng(SEED)
    columns = 6
    figure, axes = plt.subplots(
        len(SPELLS),
        columns + 1,
        figsize=(TEXT_WIDTH, TEXT_WIDTH * len(SPELLS) / (columns + 1) * 0.92),
        gridspec_kw={"wspace": 0.06, "hspace": 0.08},
    )
    authors = list(AUTHORS)
    for row_number, spell in enumerate(SPELLS):
        rows = table[table.label == spell]
        for column in range(columns):
            author = authors[column % len(authors)]
            pool = rows[rows.author == author]
            sample = pool.iloc[rng.integers(len(pool))]
            axis = axes[row_number, column]
            x, y = view_xy(sample)
            draw_path(axis, x, y)
            frame_box(axis, x, y)
            bare(axis)
            axis.set_facecolor("#f7f7f7")
            if row_number == 0:
                axis.set_title(AUTHORS[author], fontsize=7, color="#555")
        axes[row_number, 0].set_ylabel(
            spell, rotation=0, ha="right", va="center", fontsize=8
        )
        axes[row_number, 0].yaxis.set_label_coords(-0.06, 0.5)

        # Overlay: 60 samples shifted to start at the same point.
        overlay = axes[row_number, columns]
        picks = rows.iloc[rng.choice(len(rows), 60, replace=False)]
        all_x, all_y = [], []
        for _, sample in picks.iterrows():
            x, y = view_xy(sample)
            x, y = x - x[0], y - y[0]
            draw_path(overlay, x, y, width=0.6, markers=False, alpha=0.35)
            all_x.append(x)
            all_y.append(y)
        overlay.plot(0, 0, "o", ms=4, mfc="#28a050", mec="white", mew=0.6)
        frame_box(overlay, np.concatenate(all_x), np.concatenate(all_y), 0.04)
        bare(overlay)
        overlay.set_facecolor("#eef3fa")
        if row_number == 0:
            overlay.set_title("60 overlaid", fontsize=7, color="#555")
    save(figure, "spell-gallery")


def dataset_counts(table: pd.DataFrame) -> None:
    """Accepted gestures per spell, stacked by person."""
    counts = table.groupby(["label", "author"]).size().unstack().loc[SPELLS]
    figure, axis = plt.subplots(figsize=(TEXT_WIDTH * 0.48, 2.0))
    bottom = np.zeros(len(SPELLS))
    for color, author in zip(AUTHOR_COLORS, AUTHORS, strict=True):
        values = counts[author].to_numpy()
        axis.barh(
            SPELLS,
            values,
            left=bottom,
            color=color,
            label=AUTHORS[author],
            height=0.7,
        )
        bottom += values
    for position, total in enumerate(bottom):
        axis.text(
            total + 15, position, f"{int(total):,}", va="center", fontsize=7
        )
    axis.invert_yaxis()
    axis.set_xlim(0, 1200)
    axis.set_xlabel("Accepted gestures")
    axis.legend(
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.45, 1.0),
        frameon=False,
        handlelength=1,
        columnspacing=0.8,
    )
    save(figure, "dataset-counts")


def pick_normalization_sample(table: pd.DataFrame):
    """A low-frame-rate gesture with one long gap, so the steps show."""
    best = None
    for _, row in table[table.label == "alohomora"].iterrows():
        times = np.asarray(row.rawTimeS)
        if not 18 <= len(times) <= 26:
            continue
        gaps = np.diff(times)
        score = gaps.max() / np.median(gaps)
        if best is None or score > best[0]:
            best = (score, row)
    return best[1]


def normalization(table: pd.DataFrame) -> None:
    """The four steps of normalization on one real gesture."""
    row = pick_normalization_sample(table)
    times = np.asarray(row.rawTimeS)
    x, y = view_xy(row)
    points = normalize.DEFAULT_POINTS
    moments = np.linspace(times[0], times[-1], points)
    rx, ry = np.interp(moments, times, x), np.interp(moments, times, y)
    sx, sy = rx - rx[0], ry - ry[0]
    # The library's normalizer, on the mirrored path, so the numbers match
    # the pictures (the stored data, and the classifier, are not mirrored).
    mirrored = 1.0 - np.asarray(row.rawX)
    vector = normalize.normalize(
        row.rawTimeS, mirrored, row.rawY, (row.frameWidth, row.frameHeight)
    )
    steps = vector[:-1].reshape(-1, 3)

    figure = plt.figure(figsize=(TEXT_WIDTH, 3.45))
    grid = figure.add_gridspec(
        2, 4, height_ratios=[1.0, 0.40], hspace=0.62, wspace=0.45
    )
    titles = [
        f"1. Recorded\n{len(times)} points, uneven times",
        f"2. Resampled\n{points} points, even times",
        "3. Shifted\nstarts at (0, 0)",
        f"4. Steps\n{points - 1} arrows",
    ]
    axes = [figure.add_subplot(grid[0, column]) for column in range(4)]
    colors = {"cmap": "viridis", "vmin": 0, "vmax": times[-1]}

    gap = int(np.argmax(np.diff(times)))
    axes[0].plot(x, y, color="#bbbbbb", lw=0.8, zorder=1)
    axes[0].plot(
        x[gap : gap + 2],
        y[gap : gap + 2],
        color="#d62728",
        lw=1.4,
        ls=(0, (2, 1.5)),
        zorder=2,
    )
    axes[0].scatter(
        x, y, c=times, s=16, zorder=3, edgecolor="white", lw=0.4, **colors
    )
    axes[0].text(
        0.97,
        0.03,
        f"gap:\n{np.diff(times)[gap] * 1000:.0f} ms",
        transform=axes[0].transAxes,
        ha="right",
        fontsize=6.3,
        color="#d62728",
    )

    axes[1].plot(x, y, color="#dddddd", lw=2.5, zorder=1)
    scatter = axes[1].scatter(rx, ry, c=moments, s=6, zorder=3, **colors)

    axes[2].axhline(0, color="#ccc", lw=0.6, zorder=0)
    axes[2].axvline(0, color="#ccc", lw=0.6, zorder=0)
    axes[2].plot(sx, sy, color="#888", lw=0.8)
    axes[2].scatter(sx, sy, c=moments, s=6, zorder=3, **colors)
    axes[2].plot(0, 0, "o", ms=5, mfc="none", mec="#d62728", mew=1.0)

    axes[3].quiver(
        sx[:-1],
        sy[:-1],
        np.diff(sx),
        np.diff(sy),
        color="#1f3b73",
        angles="xy",
        scale_units="xy",
        scale=1,
        width=0.011,
        headwidth=3.4,
        headlength=3.6,
        headaxislength=3.2,
    )

    for number, axis in enumerate(axes):
        axis.set_title(titles[number], fontsize=7.3, loc="left")
        if number < 2:
            frame_box(axis, x, y, 0.1)
            axis.set_xlabel("x (frame-heights)", fontsize=6.5)
            axis.set_ylabel("y (down)", fontsize=6.5, labelpad=1)
        else:
            frame_box(axis, sx, sy, 0.1)
            axis.set_xlabel("dx from start", fontsize=6.5)
            axis.set_ylabel("dy from start", fontsize=6.5, labelpad=1)
        axis.tick_params(labelsize=6)
    colorbar = figure.colorbar(
        scatter, ax=axes, fraction=0.012, pad=0.012, aspect=18, shrink=0.8
    )
    colorbar.set_label("time (s)", fontsize=6.5)
    colorbar.ax.tick_params(labelsize=6)

    strip = figure.add_subplot(grid[1, :])
    limit = np.abs(steps).max()
    image = strip.imshow(
        steps.T,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        interpolation="nearest",
    )
    strip.set_yticks([0, 1, 2], ["dx", "dy", "length"])
    strip.set_xticks([0, 15, 31, 47, 62], ["1", "16", "32", "48", "63"])
    strip.set_xlabel("step")
    strip.set_title(
        "5. The classifier's input: 63 steps x (dx, dy, length) = 189 "
        f"numbers + the duration ({vector[-1]:.2f} s) = 190 numbers",
        fontsize=7.3,
        loc="left",
    )
    strip.spines[:].set_visible(False)
    colorbar = figure.colorbar(
        image, ax=strip, fraction=0.015, pad=0.015, aspect=8
    )
    colorbar.set_label("frame-heights", fontsize=6.5)
    colorbar.ax.tick_params(labelsize=6)
    save(figure, "normalization")
    print(
        "  normalization sample",
        row.sampleId,
        row.label,
        len(times),
        "positions",
    )


def typical(table: pd.DataFrame, spell: str):
    """The sample of a spell closest to the spell's mean normalized form."""
    rows = table[table.label == spell]
    vectors = np.vstack(rows.steps.to_numpy())
    distances = np.linalg.norm(vectors - vectors.mean(axis=0), axis=1)
    return rows.iloc[int(np.argmin(distances))]


def backward(table: pd.DataFrame) -> None:
    """A spell, the same spell drawn backward, and the spell it resembles."""
    pairs = [("revelio", "silencio"), ("silencio", "revelio")]
    figure, axes = plt.subplots(1, 6, figsize=(TEXT_WIDTH, 1.35))
    for number, (spell, other) in enumerate(pairs):
        x, y = view_xy(typical(table, spell))
        ox, oy = view_xy(typical(table, other))
        panels = [
            (x, y, f"{spell}"),
            (x[::-1], y[::-1], f"{spell}, backward"),
            (ox, oy, f"a real {other}"),
        ]
        for offset, (px, py, title) in enumerate(panels):
            axis = axes[number * 3 + offset]
            draw_path(axis, px, py)
            frame_box(axis, px, py)
            bare(axis)
            axis.set_facecolor("#f7f7f7" if offset != 1 else "#fdecec")
            axis.set_title(title, fontsize=7)
    save(figure, "backward-spells")


def svm_search() -> None:
    """Cross-validated log loss of the coarse SVM search."""
    results = pd.read_csv(SVM_COARSE / "results.csv")
    means = results.groupby(["kernel", "c", "gamma"]).log_loss.mean()
    figure, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH * 0.72, 2.0))
    norm = LogNorm(vmin=means.min(), vmax=means.max())
    for axis, kernel in zip(axes, ["rbf", "poly"], strict=True):
        grid = means[kernel].unstack()
        image = axis.imshow(grid.to_numpy(), cmap="viridis_r", norm=norm)
        best = np.unravel_index(np.argmin(grid.to_numpy()), grid.shape)
        for (row, column), value in np.ndenumerate(grid.to_numpy()):
            axis.text(
                column,
                row,
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if value > 0.05 else "black",
                fontweight="bold" if (row, column) == best else "normal",
            )
        axis.set_xticks(range(grid.shape[1]), [f"{g:g}" for g in grid.columns])
        axis.set_yticks(range(grid.shape[0]), [f"{c:g}" for c in grid.index])
        axis.set_xlabel("gamma")
        axis.set_title(f"kernel = {kernel}")
        axis.spines[:].set_visible(False)
    axes[0].set_ylabel("C (margin penalty)")
    colorbar = figure.colorbar(image, ax=axes, fraction=0.03, pad=0.02)
    colorbar.set_label("log loss (lower is better)", fontsize=7)
    ticks = [0.01, 0.03, 0.1, 0.3]
    colorbar.set_ticks(ticks, labels=[f"{tick:g}" for tick in ticks])
    colorbar.minorticks_off()
    colorbar.ax.tick_params(labelsize=6)
    save(figure, "svm-search")


def confusion_axes(axis, matrix, labels, title, cmap) -> None:
    shown = np.where(matrix > 0, matrix, np.nan)
    axis.imshow(shown, cmap=cmap, vmin=0, vmax=matrix.max())
    for (row, column), value in np.ndenumerate(matrix):
        if value:
            dark = value > matrix.max() * 0.55
            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if dark else "black",
            )
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xticks(np.arange(-0.5, len(labels)), minor=True)
    axis.set_yticks(np.arange(-0.5, len(labels)), minor=True)
    axis.grid(which="minor", color="#e5e5e5", lw=0.5)
    axis.tick_params(which="minor", length=0)
    axis.spines[:].set_visible(False)
    axis.set_title(title)
    axis.set_xlabel("predicted spell")


def svm_confusion() -> None:
    """Confusion matrices of the SVM on spells and on backward spells."""
    table = pd.read_parquet(SVM_MODEL / "predictions.parquet")
    spells = table[table.kind == "spell"]
    source = spells.set_index("sampleId").correctLabel
    backward_cases = table[table.kind == "backward"].copy()
    backward_cases["source"] = backward_cases.sampleId.map(source)

    def matrix(true, predicted):
        frame = pd.crosstab(true, predicted).reindex(
            index=SPELLS, columns=SPELLS, fill_value=0
        )
        return frame.to_numpy()

    figure, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.0))
    confusion_axes(
        axes[0],
        matrix(spells.correctLabel, spells.predictedLabel),
        SPELLS,
        "(a) Test spells: 1,418 of 1,421 right",
        "Blues",
    )
    axes[0].set_ylabel("true spell")
    confusion_axes(
        axes[1],
        matrix(backward_cases.source, backward_cases.predictedLabel),
        SPELLS,
        "(b) Backward spells: what they were called",
        "Reds",
    )
    axes[1].set_ylabel("spell drawn backward")
    figure.subplots_adjust(wspace=0.55)
    save(figure, "svm-confusion")


def svm_threshold() -> None:
    """How the rates change with the confidence threshold."""
    metrics = pd.read_csv(SVM_MODEL / "metrics.csv")
    curve = metrics[metrics.section == "curve"].pivot(
        index="threshold", columns="name", values="value"
    )
    names = {
        "recognition_rate": "spell recognized (right)",
        "missed_rate": "spell missed",
        "misrecognition_rate": "spell named wrong",
        "backward_false_trigger_rate": "backward spell triggers",
    }
    figure, axis = plt.subplots(figsize=(TEXT_WIDTH * 0.48, 2.0))
    for name, label in names.items():
        axis.plot(
            curve.index,
            curve[name],
            label=label,
            color=CURVE_COLORS[name],
            lw=1.6
            if name in ("recognition_rate", "backward_false_trigger_rate")
            else 1.0,
        )
    axis.axhline(0.05, color="#999", lw=0.6, ls="--")
    axis.text(0.01, 0.07, "5% limit", fontsize=6.5, color="#777")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("confidence threshold")
    axis.set_ylabel("share of test cases")
    axis.legend(loc="center left", frameon=False, bbox_to_anchor=(0, 0.45))
    save(figure, "svm-threshold")


def main() -> None:
    table = load()
    spell_gallery(table)
    dataset_counts(table)
    normalization(table)
    backward(table)
    svm_search()
    svm_confusion()
    svm_threshold()


if __name__ == "__main__":
    main()
