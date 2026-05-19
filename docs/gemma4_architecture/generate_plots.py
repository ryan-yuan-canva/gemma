"""Generate explanatory plots for the Gemma 4 architecture write-up.

Produces:
  - yoco_layer_diagram.png : block diagram of the YOCO self-decoder /
    cross-decoder split used in Gemma 4 E2B / E4B.
  - kv_cache_savings.png   : KV-cache layer-count comparison (dense vs. YOCO).
  - gemma4_variants.png    : compact overview of the four Gemma 4 variants.
  - attention_pattern.png  : interleaved local-sliding / global attention,
    plus the YOCO cache-share pattern across the 35 layers of E4B.
"""

from __future__ import annotations

import os

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def _save(fig: plt.Figure, name: str) -> None:
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def yoco_layer_diagram() -> None:
    """Block diagram of the self-decoder / cross-decoder split (E4B, 35 layers)."""
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    self_color = "#4C9AFF"
    cross_color = "#B37FEB"
    cache_color = "#FFAB00"
    arrow_color = "#5E6C84"

    ax.add_patch(FancyBboxPatch((0.4, 0.6), 4.2, 5.4,
                                boxstyle="round,pad=0.05,rounding_size=0.15",
                                fc="#E6F0FF", ec=self_color, lw=2))
    ax.text(2.5, 5.7, "Self-Decoder\n(layers 1–15)",
            ha="center", va="center", fontsize=12, fontweight="bold",
            color=self_color)

    for i in range(5):
        y = 4.5 - i * 0.75
        ax.add_patch(FancyBboxPatch((1.0, y - 0.25), 3.0, 0.5,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=self_color, ec="white", lw=1.2, alpha=0.85))
        label = ["Layer 1", "Layer 2", "...", "Layer 14", "Layer 15"][i]
        ax.text(2.5, y, label, ha="center", va="center",
                fontsize=10, color="white", fontweight="bold")

    ax.text(2.5, 0.85, "Computes its own K/V\n(written to paged cache)",
            ha="center", va="center", fontsize=9, color=self_color, style="italic")

    ax.add_patch(FancyBboxPatch((5.0, 2.4), 1.8, 2.0,
                                boxstyle="round,pad=0.05,rounding_size=0.12",
                                fc="#FFF7E0", ec=cache_color, lw=2))
    ax.text(5.9, 4.05, "Reference\nKV cache", ha="center", va="center",
            fontsize=11, fontweight="bold", color="#B66A00")
    ax.text(5.9, 3.05, "(produced by\nlayer 15)", ha="center", va="center",
            fontsize=8.5, color="#B66A00", style="italic")

    ax.add_patch(FancyBboxPatch((7.2, 0.6), 4.4, 5.4,
                                boxstyle="round,pad=0.05,rounding_size=0.15",
                                fc="#F4ECFF", ec=cross_color, lw=2))
    ax.text(9.4, 5.7, "Cross-Decoder\n(layers 16–35)",
            ha="center", va="center", fontsize=12, fontweight="bold",
            color=cross_color)

    for i in range(5):
        y = 4.5 - i * 0.75
        ax.add_patch(FancyBboxPatch((7.7, y - 0.25), 3.4, 0.5,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=cross_color, ec="white", lw=1.2, alpha=0.85))
        label = ["Layer 16", "Layer 17", "...", "Layer 34", "Layer 35"][i]
        ax.text(9.4, y, label, ha="center", va="center",
                fontsize=10, color="white", fontweight="bold")

    ax.text(9.4, 0.85, "Reuses reference KV cache\n(no new K/V allocated)",
            ha="center", va="center", fontsize=9, color=cross_color, style="italic")

    ax.add_patch(FancyArrowPatch((4.6, 3.4), (5.0, 3.4),
                                 arrowstyle="-|>", mutation_scale=18,
                                 color=arrow_color, lw=2))
    ax.text(4.8, 3.65, "write", ha="center", va="bottom",
            fontsize=8.5, color=arrow_color)

    for y in (4.0, 3.4, 2.8):
        ax.add_patch(FancyArrowPatch((6.8, y), (7.2, y),
                                     arrowstyle="-|>", mutation_scale=15,
                                     color=arrow_color, lw=1.6, alpha=0.85))
    ax.text(7.0, 2.45, "read (shared)", ha="center", va="top",
            fontsize=8.5, color=arrow_color)

    ax.text(6.0, 6.55,
            "Gemma 4 E2B / E4B — YOCO (You Only Cache Once)",
            ha="center", va="center", fontsize=14, fontweight="bold",
            color="#172B4D")
    ax.text(6.0, 6.18,
            "Last 20 layers reuse the KV cache produced by layer 15 → cache stored for 15 layers, not 35.",
            ha="center", va="center", fontsize=10, color="#42526E")

    _save(fig, "yoco_layer_diagram.png")


def kv_cache_savings() -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.0))

    labels = ["Dense\n(no sharing)", "Gemma 4 YOCO\n(E2B / E4B)"]
    layers_cached = [35, 15]
    colors = ["#8993A4", "#36B37E"]

    bars = ax.bar(labels, layers_cached, color=colors, width=0.55,
                  edgecolor="white", linewidth=2)
    for bar, value in zip(bars, layers_cached):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.6, f"{value} layers",
                ha="center", va="bottom", fontsize=12, fontweight="bold")

    pct = (1 - layers_cached[1] / layers_cached[0]) * 100
    ax.annotate(f"−{pct:.0f}% KV-cache layers",
                xy=(1, layers_cached[1]),
                xytext=(0.5, 28),
                ha="center", fontsize=11, fontweight="bold", color="#36B37E",
                arrowprops=dict(arrowstyle="->", color="#36B37E", lw=1.6))

    ax.set_ylabel("Layers that allocate their own KV cache", fontsize=11)
    ax.set_ylim(0, 40)
    ax.set_title("KV-cache footprint: dense vs. YOCO (35-layer model)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, ls=":", alpha=0.5)

    _save(fig, "kv_cache_savings.png")


def gemma4_variants() -> None:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")

    variants = [
        ("E2B",      "~2 B effective\n(YOCO)",     "#36B37E"),
        ("E4B",      "~4 B effective\n(YOCO)",     "#00B8D9"),
        ("26B MoE",  "26 B total\n4 B active/token", "#6554C0"),
        ("31B Dense", "31 B dense\nflagship",      "#FF5630"),
    ]

    box_w, box_h, gap = 2.4, 3.0, 0.4
    x0 = (12 - (box_w * 4 + gap * 3)) / 2
    for i, (name, desc, color) in enumerate(variants):
        x = x0 + i * (box_w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.7), box_w, box_h,
                                    boxstyle="round,pad=0.04,rounding_size=0.18",
                                    fc=color, ec="white", lw=2, alpha=0.92))
        ax.text(x + box_w / 2, 0.7 + box_h - 0.55, name,
                ha="center", va="center", fontsize=18, fontweight="bold",
                color="white")
        ax.text(x + box_w / 2, 0.7 + box_h / 2 - 0.25, desc,
                ha="center", va="center", fontsize=10.5, color="white")
        tag = "YOCO + sliding window" if i < 2 else (
            "MoE routing" if i == 2 else "Dense Transformer")
        ax.text(x + box_w / 2, 0.95, tag,
                ha="center", va="center", fontsize=9, color="white",
                style="italic", alpha=0.95)

    ax.text(6.0, 4.55, "Gemma 4 — model variants",
            ha="center", va="center", fontsize=15, fontweight="bold",
            color="#172B4D")
    ax.text(6.0, 4.15,
            "Two architecture families share one weight-tying & training recipe.",
            ha="center", va="center", fontsize=10, color="#42526E")

    _save(fig, "gemma4_variants.png")


def attention_pattern() -> None:
    """Per-layer view: attention type and KV-cache-share status across 35 layers."""
    n_layers = 35
    yoco_split = 15

    rng = np.random.default_rng(0)
    pattern = []
    for i in range(n_layers):
        pattern.append("global" if (i + 1) % 6 == 0 else "local")
    _ = rng

    fig, ax = plt.subplots(figsize=(13, 3.4))

    local_color = "#4C9AFF"
    global_color = "#FF8B00"
    own_edge = "#172B4D"
    shared_edge = "#B37FEB"

    for i, kind in enumerate(pattern):
        is_shared = i >= yoco_split
        face = local_color if kind == "local" else global_color
        edge = shared_edge if is_shared else own_edge
        lw = 2.2 if is_shared else 1.0
        ax.add_patch(FancyBboxPatch((i + 0.1, 0.4), 0.8, 1.4,
                                    boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=face, ec=edge, lw=lw))
        ax.text(i + 0.5, 1.1, str(i + 1), ha="center", va="center",
                fontsize=8, color="white", fontweight="bold")

    ax.plot([yoco_split + 0.0, yoco_split + 0.0], [0.2, 2.1],
            color="#B37FEB", lw=2, ls="--")
    ax.text(yoco_split, 2.25,
            "YOCO split: layers 16–35 reuse cache from layer 15",
            ha="center", va="bottom", fontsize=10, color="#6554C0",
            fontweight="bold")

    ax.text(-0.3, 1.1, "Layer", ha="right", va="center", fontsize=10,
            color="#42526E")

    legend_handles = [
        mpatches.Patch(color=local_color, label="Local (sliding-window) attention"),
        mpatches.Patch(color=global_color, label="Global attention (every 6th layer)"),
        mpatches.Patch(facecolor="white", edgecolor=own_edge, lw=1.0,
                       label="Owns its KV cache"),
        mpatches.Patch(facecolor="white", edgecolor=shared_edge, lw=2.2,
                       label="Shares KV cache (YOCO)"),
    ]
    ax.legend(handles=legend_handles, loc="lower center",
              bbox_to_anchor=(0.5, -0.35), ncol=4, frameon=False, fontsize=9)

    ax.set_xlim(-0.5, n_layers + 0.5)
    ax.set_ylim(-0.2, 2.7)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title("Gemma 4 E4B — per-layer attention type & KV-cache ownership",
                 fontsize=13, fontweight="bold", pad=10)

    _save(fig, "attention_pattern.png")


def main() -> None:
    yoco_layer_diagram()
    kv_cache_savings()
    gemma4_variants()
    attention_pattern()


if __name__ == "__main__":
    main()
