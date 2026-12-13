"""Make the data figures of the final report from the repository's data.

Run from the repository root:

    uv run python submissions/final-report/make_figures.py

Reads the training data (``training-data/``), the stored training runs of
the four models (``reports/<family>/training/``) and nothing else, and
writes PDF figures (and PNG copies for a quick look) into
``submissions/final-report/figures/``. Paths are drawn as the caster sees
them, mirrored like the app's live view; every number is computed from the
stored, unmirrored positions by the shared library.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from wand_core import normalize  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
TRAINING_DATA = ROOT / "training-data" / "gestures.parquet"
# The final model of each family, in the order of the report's table.
MODELS = {
    "MLP": ROOT / "reports/mlp/training/mlp-20261212-204456",
    "SVM": ROOT / "reports/svm/training/svm-20261212-195143",
    "Logistic regression": ROOT
    / "reports/logreg/training/logreg-20261212-204944",
    "Random forest": ROOT / "reports/forest/training/forest-20261212-205957",
}
MODEL_COLORS = ["#4C72B0", "#DD8452", "#8172B3", "#55A868"]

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
SHORT = {spell: spell[:4] for spell in SPELLS}
TEXT_WIDTH = 6.5  # inches, the report's text width
SEED = 7

# Path colors run from green (start) to red (end), as in the app.
PATH_MAP = LinearSegmentedColormap.from_list(
    "path", ["#28a050", "#e0b020", "#e03030"]
)
AUTHOR_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#8172B3"]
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


def confusion_axes(axis, matrix, labels, title, cmap, fontsize=6.5) -> None:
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
                fontsize=fontsize,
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


def predictions(name: str) -> pd.DataFrame:
    return pd.read_parquet(MODELS[name] / "predictions.parquet")


def model_confusions() -> None:
    """Confusion matrices of the four models on the test spells, in a row."""
    figure, axes = plt.subplots(
        1, len(MODELS), figsize=(TEXT_WIDTH, 2.05), sharey=True
    )
    for axis, name in zip(axes, MODELS, strict=True):
        table = predictions(name)
        spells = table[table.kind == "spell"]
        matrix = (
            pd.crosstab(spells.correctLabel, spells.predictedLabel)
            .reindex(index=SPELLS, columns=SPELLS, fill_value=0)
            .to_numpy()
        )
        right = int(np.trace(matrix))
        confusion_axes(
            axis,
            matrix,
            [SHORT[spell] for spell in SPELLS],
            f"{name}\n{matrix.sum() - right} of {matrix.sum():,} wrong",
            "Blues",
            fontsize=4.6,
        )
        axis.tick_params(labelsize=6)
        axis.title.set_fontsize(7.5)
        axis.set_xlabel("")
    axes[0].set_ylabel("true spell")
    figure.supxlabel("predicted spell", fontsize=8, y=-0.02)
    figure.subplots_adjust(wspace=0.08)
    save(figure, "confusion-models")


def rejection_curves() -> None:
    """Backward spells accepted, and real spells recognized, by threshold."""
    thresholds = np.linspace(0.5, 0.999, 300)
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(TEXT_WIDTH, 1.9), sharex=True
    )
    for name, color in zip(MODELS, MODEL_COLORS, strict=True):
        table = predictions(name)
        spells = table[table.kind == "spell"]
        backward = table[table.kind == "backward"]
        right_spell = spells.correctLabel == spells.predictedLabel
        recognized = [
            float(((spells.confidence >= t) & right_spell).mean())
            for t in thresholds
        ]
        accepted = [
            float((backward.confidence >= t).mean()) for t in thresholds
        ]
        left.plot(thresholds, recognized, color=color, lw=1.4, label=name)
        right.plot(thresholds, accepted, color=color, lw=1.4, label=name)
    left.set_title("Real spells recognized (higher is better)")
    right.set_title("Backward spells accepted (lower is better)")
    left.set_ylim(0.9, 1.002)
    right.set_ylim(0, 1.02)
    for axis in (left, right):
        axis.set_xlabel("confidence threshold")
        axis.grid(color="#eeeeee", lw=0.6)
    left.legend(loc="lower left", frameon=False)
    save(figure, "rejection-curves")


def main() -> None:
    table = load()
    spell_gallery(table)
    normalization(table)
    backward(table)
    model_confusions()
    rejection_curves()


if __name__ == "__main__":
    main()
