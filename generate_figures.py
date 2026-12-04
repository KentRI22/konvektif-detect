# generate_figures.py
# ════════════════════════════════════════════════════════════════════════
# Penghasil gambar ilustrasi naskah skripsi
# "Deteksi Otomatis Awan Konvektif pada Citra Himawari-9 (B13/IR1)
#  Berbasis CNN di Wilayah Jawa Barat"
#
#   gambar_2_1_resnet_transfer.png    Blok residual bottleneck ResNet-50 + transfer learning dua fase
#   gambar_2_2_awan_konvektif_bt.png  Penampang vertikal perkembangan awan konvektif & ambang BT
#   gambar_3_1_peta_kisi_jabar.png    Bounding box wilayah kajian & kisi 1×2 patch
#   gambar_3_2_use_case.png           Use Case Diagram sistem pemantauan (selaras app.py)
#
# Hanya memakai matplotlib + numpy (tanpa Graphviz). Cartopy OPSIONAL: bila
# terpasang dan dapat mengunduh Natural Earth, Gambar 3.1 diberi garis pantai.
#
# Pemakaian:
#   py -3.13 generate_figures.py                  # semua gambar, 300 DPI, folder ./gambar
#   py -3.13 generate_figures.py --only 2_1 3_2   # sebagian gambar
#   py -3.13 generate_figures.py --svg            # tambah versi vektor .svg
#   py -3.13 generate_figures.py --no-coast       # Gambar 3.1 tanpa garis pantai
# ════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import (Circle, Ellipse, FancyArrowPatch, FancyBboxPatch,  # noqa: E402
                                Patch, Polygon, Rectangle)
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

# ════════════════════════════════════════════════════════════════════════
# 1. KONSTANTA (identik dengan fc3_inference.py & app.py)
# ════════════════════════════════════════════════════════════════════════
# Bounding box sesuai KODE (fc3_inference.py). Naskah saat ini menulis
# 5,88–7,90°LS; grid piksel aktual hasil crop adalah −5,85 s.d. −7,85 (41 baris).
LAT_MIN, LAT_MAX = -7.85, -5.83
LON_MIN, LON_MAX = 104.8, 108.88
GRID_RES = 0.05            # derajat, produk JAXA P-Tree full disk 2401×2401
PATCH = 32                 # piksel
ZONE_SPLIT_LON = 106.4     # fc3.get_region: < 106,4°BT = barat
KM_PER_DEG = 111.32

# Hiperparameter transfer learning (Tabel konfigurasi di naskah Bab III)
PHASE1 = {"lr": r"$1 \times 10^{-3}$", "epoch": "maks. 5 epoch", "extra": "—"}
PHASE2 = {"lr": r"$1 \times 10^{-4}$", "epoch": "maks. 15 epoch", "extra": "early stopping, patience 5"}

# Palet kelas — sama dengan app.py (lolos uji separasi buta warna)
CLASS_COLORS = {0: "#3B8BD0", 1: "#D9A520", 2: "#E3521B", 3: "#A01C2E"}
CLASS_NAMES = {0: "Low Cloud / Clear Sky", 1: "Mid-level Cloud",
               2: "Moderate Convection", 3: "Deep Convection"}
CLASS_BT = {0: "BT ≥ 273 K", 1: "260 ≤ BT < 273 K", 2: "235 ≤ BT < 260 K", 3: "BT < 235 K"}

INK, INK2, INK3 = "#0F172A", "#334155", "#64748B"
LINE = "#CBD5E1"
SOFT = "#F1F5F9"
BLUE, BLUE_SOFT = "#0B63B6", "#E8F1FB"
GREEN, GREEN_SOFT = "#047857", "#E7F6EF"
GRAY_SOFT = "#E5E7EB"

REF_PLACES = [  # (nama, lintang, bujur, tampil label)
    ("Serang", -6.120, 106.150, True), ("Jakarta", -6.175, 106.827, True),
    ("Bogor", -6.595, 106.806, True), ("Sukabumi", -6.922, 106.927, True),
    ("Karawang", -6.305, 107.301, False), ("Bandung", -6.917, 107.619, True),
    ("Garut", -7.218, 107.909, True), ("Indramayu", -6.327, 108.325, False),
    ("Cirebon", -6.706, 108.557, True), ("Tasikmalaya", -7.327, 108.221, True),
    ("Pangandaran", -7.686, 108.654, False), ("Pandeglang", -6.308, 106.106, False),
]


def setup_style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    sans = next((n for n in ("Arial", "Liberation Sans", "Helvetica", "DejaVu Sans") if n in names), "DejaVu Sans")
    mpl.rcParams.update({
        "font.family": sans,
        "font.size": 10,
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": True,
        "text.color": INK,
        "axes.edgecolor": INK3,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "hatch.linewidth": 0.6,
    })


def dec(x, d=2) -> str:
    return f"{x:.{d}f}".replace("-", "−").replace(".", ",")


# ════════════════════════════════════════════════════════════════════════
# 2. HELPER GAMBAR DIAGRAM
# ════════════════════════════════════════════════════════════════════════
def box(ax, x, y, w, h, text, fc="white", ec=INK2, fs=9.5, bold=False, color=INK, lw=1.2,
        hatch=None, ls="solid", rounding=0.12, align="center", zorder=3, text_bg=None):
    """Kotak bersudut bulat; (x, y) = pusat."""
    p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                       fc=fc, ec=ec, lw=lw, hatch=hatch, ls=ls, zorder=zorder)
    ax.add_patch(p)
    tx = x if align == "center" else x - w / 2 + 0.12
    bbox = (dict(boxstyle="round,pad=0.25", fc=text_bg, ec="none") if text_bg else None)
    ax.text(tx, y, text, ha=align, va="center", fontsize=fs, color=color, bbox=bbox,
            fontweight="bold" if bold else "normal", zorder=zorder + 1, linespacing=1.35)
    return p


def arrow(ax, p0, p1, color=INK2, lw=1.4, style="-|>", ms=12, ls="solid", rad=0.0, zorder=2, shrink=0):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", zorder=zorder, shrinkA=shrink, shrinkB=shrink)
    ax.add_patch(a)
    return a


def halo(t, w=3.0, c="white"):
    t.set_path_effects([pe.withStroke(linewidth=w, foreground=c)])
    return t


def save(fig, out_dir: Path, name: str, dpi: int, svg: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{name}.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
    if svg:
        fig.savefig(out_dir / f"{name}.svg", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"  ✓ {p}")


# ════════════════════════════════════════════════════════════════════════
# 3. GAMBAR 2.1 — BLOK RESIDUAL RESNET-50 & TRANSFER LEARNING DUA FASE
# ════════════════════════════════════════════════════════════════════════
def fig_2_1(out_dir, dpi, svg):
    fig = plt.figure(figsize=(13.0, 7.2))
    axL = fig.add_axes([0.0, 0.0, 0.34, 1.0])
    axR = fig.add_axes([0.36, 0.0, 0.64, 1.0])
    for ax in (axL, axR):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
    axR.set_xlim(0, 18.8)

    # ── (a) Blok residual bottleneck ────────────────────────────────────
    ax = axL
    ax.set_xlim(0, 10 * (0.34 * 13.0) / 7.2)   # skala x = skala y agar lingkaran tidak gepeng
    ax.text(0.15, 9.65, "(a) Blok residual bottleneck ResNet-50", fontsize=12, fontweight="bold", va="top")
    cx, bw = 3.05, 2.75
    box(ax, cx, 8.55, bw, 0.62, "Masukan  x\n(256 kanal)", fc=SOFT, ec=INK3, fs=9.5)
    for y, t in ((7.25, "Conv 1×1, 64\nBatchNorm → ReLU"), (5.80, "Conv 3×3, 64\nBatchNorm → ReLU"),
                 (4.35, "Conv 1×1, 256\nBatchNorm")):
        box(ax, cx, y, bw, 0.9, t, fc=BLUE_SOFT, ec=BLUE, fs=9.5)
    arrow(ax, (cx, 8.24), (cx, 7.70))
    arrow(ax, (cx, 6.80), (cx, 6.25))
    arrow(ax, (cx, 5.35), (cx, 4.80))
    ax.add_patch(Circle((cx, 3.05), 0.32, fc="white", ec=INK, lw=1.5, zorder=4))
    ax.text(cx, 3.07, "+", ha="center", va="center", fontsize=16, fontweight="bold", zorder=5)
    arrow(ax, (cx, 3.90), (cx, 3.37))
    ax.text(cx + 0.18, 3.62, r"$\mathcal{F}(x)$", fontsize=11, ha="left", va="center", color=BLUE)
    sx = cx - bw / 2 - 0.55
    ax.plot([cx - bw / 2, sx, sx], [8.55, 8.55, 3.05], color=GREEN, lw=1.8, zorder=1)
    arrow(ax, (sx, 3.05), (cx - 0.33, 3.05), color=GREEN, lw=1.8)
    ax.text(sx - 0.12, 5.8, "shortcut identitas  x", rotation=90, ha="right", va="center",
            fontsize=9.5, color=GREEN, fontweight="bold")
    bx = cx + bw / 2 + 0.3
    ax.plot([bx - 0.12, bx, bx, bx - 0.12], [7.7, 7.7, 3.9, 3.9], color=BLUE, lw=1.2)
    ax.text(bx + 0.1, 5.8, r"jalur residual  $\mathcal{F}(x)$", rotation=270, ha="left", va="center",
            fontsize=9.5, color=BLUE, fontweight="bold")
    box(ax, cx, 2.05, 1.5, 0.55, "ReLU", fc=BLUE_SOFT, ec=BLUE, fs=9.5)
    arrow(ax, (cx, 2.73), (cx, 2.33))
    arrow(ax, (cx, 1.77), (cx, 1.3))
    ax.text(cx, 1.05, r"Keluaran  $y = \mathrm{ReLU}\,(\mathcal{F}(x) + x)$", ha="center", va="top", fontsize=10.5)
    ax.text(0.15, 0.42, "ResNet-50: 16 blok bottleneck dalam 4 tahap (3, 4, 6, 3).\n"
                        "Blok pertama tiap tahap memakai shortcut proyeksi Conv 1×1.",
            fontsize=8.3, color=INK3, va="center", linespacing=1.4)

    # ── (b) Transfer learning dua fase ──────────────────────────────────
    ax = axR
    ax.text(0.3, 9.65, "(b) Strategi transfer learning dua fase", fontsize=12, fontweight="bold", va="top")
    # pipeline masukan (bersama)
    y0 = 8.45
    steps = [
        (1.85, "Patch BT IR1\n32×32 piksel\n(tbb_13)"),
        (5.65, "Normalisasi 180–330 K\nreplikasi 3 kanal\nresize 224×224"),
        (9.45, "Normalisasi\nmean/std ImageNet"),
    ]
    for x, t in steps:
        box(ax, x, y0, 3.3, 1.05, t, fc=SOFT, ec=INK3, fs=8.8)
    arrow(ax, (3.52, y0), (3.98, y0))
    arrow(ax, (7.32, y0), (7.78, y0))
    ax.text(11.35, y0, "→ masukan model pada\n    kedua fase", fontsize=8.8, color=INK3, va="center")

    def lane(yc, title, frozen: bool, cfg, tag_color):
        ax.add_patch(FancyBboxPatch((0.15, yc - 1.38), 18.45, 2.76, boxstyle="round,pad=0,rounding_size=0.18",
                                    fc="white", ec=LINE, lw=1.0, zorder=0))
        ax.text(0.45, yc + 1.12, title, fontsize=10.5, fontweight="bold", va="center", color=tag_color)
        yb = yc - 0.15
        if frozen:
            box(ax, 3.2, yb, 5.0, 1.25, "Backbone ResNet-50 pralatih ImageNet\nconv1 – layer4  (23,5 juta parameter)\n"
                                       "DIBEKUKAN (frozen) — bobot tetap", fc=GRAY_SOFT, ec="#94A3B8", fs=8.8,
                hatch="////", color=INK, text_bg="white")
        else:
            box(ax, 3.2, yb, 5.0, 1.25, "Backbone ResNet-50\nconv1 – layer4\n"
                                       "DIBUKA (unfrozen) — fine-tuning", fc=BLUE_SOFT, ec=BLUE, fs=8.8)
        box(ax, 7.35, yb, 2.3, 1.25, "Global\nAverage\nPooling (2048)", fc="white", ec=INK3, fs=8.6)
        head = "Classifier baru\nFC 2048 → 4\n+ softmax" if frozen else "Classifier\n(lanjutan Fase 1)\nFC 2048 → 4"
        box(ax, 10.45, yb, 2.9, 1.25, head, fc="#FDECEC", ec=CLASS_COLORS[3], fs=8.8)
        arrow(ax, (5.72, yb), (6.18, yb))
        arrow(ax, (8.52, yb), (8.98, yb))
        # konfigurasi
        cfg_txt = (f"Optimizer  Adam\nLearning rate  {cfg['lr']}\nBatch size  32 · {cfg['epoch']}"
                   + (f"\n{cfg['extra']}" if cfg["extra"] != "—" else ""))
        ax.text(12.35, yb, "→", fontsize=14, va="center", ha="center", color=INK2)
        ax.add_patch(FancyBboxPatch((12.75, yb - 0.75), 5.6, 1.5, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=SOFT, ec=LINE, lw=1.0))
        ax.text(12.95, yb, cfg_txt, fontsize=8.8, va="center", linespacing=1.45, color=INK)

    lane(6.0, "Fase 1 — Feature extraction: hanya classifier yang dilatih", True, PHASE1, INK2)
    lane(2.55, "Fase 2 — Fine-tuning: seluruh lapisan dilatih dengan learning rate kecil", False, PHASE2, BLUE)
    arrow(ax, (10.45, 4.47), (10.45, 3.95), color=INK, lw=1.6)
    ax.text(10.7, 4.22, "bobot hasil Fase 1 menjadi titik awal Fase 2", fontsize=8.6, va="center", color=INK2,
            style="italic")
    arrow(ax, (9.0, 7.85), (9.0, 7.36), color=INK3, lw=1.2)
    ax.text(0.3, 0.8, "Keluaran: checkpoint dengan validation loss terendah (best_resnet50.pth).\nKelas: "
                      "0 Low Cloud / Clear Sky · 1 Mid-level Cloud · 2 Moderate Convection · 3 Deep Convection.",
            fontsize=8.6, color=INK2, va="center")
    handles = [Patch(fc=GRAY_SOFT, ec="#94A3B8", hatch="////", label="Dibekukan (tidak diperbarui)"),
               Patch(fc=BLUE_SOFT, ec=BLUE, label="Diperbarui saat fine-tuning"),
               Patch(fc="white", ec=INK3, label="Tanpa parameter"),
               Patch(fc="#FDECEC", ec=CLASS_COLORS[3], label="Classifier 4 kelas (dilatih di kedua fase)")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=4, frameon=False, fontsize=8.6,
              handlelength=1.8, columnspacing=1.2)
    save(fig, out_dir, "gambar_2_1_resnet_transfer", dpi, svg)


# ════════════════════════════════════════════════════════════════════════
# 4. GAMBAR 2.2 — PENAMPANG VERTIKAL AWAN KONVEKTIF & AMBANG BT
# ════════════════════════════════════════════════════════════════════════
T_SFC, LAPSE, Z_TROP = 300.0, 6.5, 16.0     # profil tropis ilustratif (K, K/km, km)


def temp_at(z):
    z = np.asarray(z, dtype=float)
    return np.where(z <= Z_TROP, T_SFC - LAPSE * z, T_SFC - LAPSE * Z_TROP)


def height_at(T):
    T = np.asarray(T, dtype=float)
    return np.clip((T_SFC - T) / LAPSE, 0, None)


def _blob(ax, circles, fc="white", ec="#94A3B8", lw=1.6, zorder=3):
    """Gambar gabungan lingkaran/elips sebagai satu awan (garis tepi hanya di luar)."""
    for c in circles:
        c2 = mpl.patches.Ellipse(c[0], c[1], c[2], fc=ec, ec=ec, lw=lw * 2, zorder=zorder)
        ax.add_patch(c2)
    for c in circles:
        ax.add_patch(mpl.patches.Ellipse(c[0], c[1], c[2], fc=fc, ec="none", zorder=zorder + 0.1))


def _tower(cx, base, top, w_base, w_top=None, n=None, aspect=1.0):
    """Elips bertumpuk dari dasar ke puncak (aspek data: 1 km ≈ 1 unit x)."""
    w_top = w_top if w_top is not None else w_base * 0.8
    n = n or max(3, int((top - base) / 0.75) + 2)
    hgt = 1.45 * aspect
    out = []
    for i, z in enumerate(np.linspace(base + hgt / 2, top - hgt / 2, n)):
        f = i / max(n - 1, 1)
        w = w_base + (w_top - w_base) * f
        for dx in (-w * 0.3, 0.0, w * 0.3):
            out.append(((cx + dx, z), w * 0.66, hgt))
    return out


def fig_2_2(out_dir, dpi, svg):
    fig, ax = plt.subplots(figsize=(13.0, 7.6))
    fig.subplots_adjust(left=0.07, right=0.86, top=0.93, bottom=0.2)
    xmax = 17.5
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 18)

    # pita latar berdasarkan suhu lingkungan (ketinggian isoterm)
    z273, z260, z235 = (float(height_at(t)) for t in (273, 260, 235))
    bands = [(0, z273, 0), (z273, z260, 1), (z260, z235, 2), (z235, 18, 3)]
    for lo, hi, k in bands:
        ax.axhspan(lo, hi, xmin=0, xmax=1, color=CLASS_COLORS[k], alpha=0.07, zorder=0, lw=0)
    for z, T, lab in ((z273, 273, "isoterm 273 K (≈ 0 °C, tingkat beku)"), (z260, 260, "isoterm 260 K (≈ −13 °C)"),
                      (z235, 235, "isoterm 235 K (≈ −38 °C), ambang awan konvektif dalam")):
        ax.axhline(z, color=INK2, lw=1.0, ls=(0, (5, 3)), zorder=1)
        halo(ax.text(0.15, z + 0.12, lab, fontsize=8.8, color=INK2, va="bottom"))
    ax.axhline(Z_TROP, color=INK, lw=1.4, zorder=1)
    halo(ax.text(0.15, Z_TROP + 0.12, "tropopause (± 16 km, ± 196 K)", fontsize=8.8, fontweight="bold",
                 va="bottom"))
    # tanah
    ax.add_patch(Rectangle((0, -0.6), xmax, 0.6, fc="#D6C7A1", ec="none", zorder=1, clip_on=False))
    ax.axhline(0, color="#8B7A50", lw=1.4, zorder=2)

    xs = [2.0, 5.4, 8.8, 12.6]
    # 1. Cerah / cumulus humilis
    _blob(ax, _tower(xs[0], 1.0, 2.5, 1.6, 1.3, n=2))
    # 2. Awan menengah: cumulus mediocris + lapisan altostratus tipis
    _blob(ax, _tower(xs[1], 1.0, 5.2, 1.6, 1.3, n=4))
    _blob(ax, [((xs[1] + dx, 5.75), 1.3, 0.6) for dx in (-1.2, -0.6, 0.0, 0.6, 1.2)], zorder=2.5)
    # 3. Cumulus congestus (konveksi sedang)
    _blob(ax, _tower(xs[2], 1.0, 8.6, 2.0, 1.5, n=7))
    # 4. Cumulonimbus: menara + anvil + overshooting top
    cb = xs[3]
    _blob(ax, _tower(cb, 1.0, 13.0, 2.5, 2.1, n=11))
    anvil = [((cb + dx, 13.55 - 0.1 * abs(dx)), 1.7, 1.2) for dx in np.linspace(-3.0, 3.2, 12)]
    anvil += [((cb + dx, 14.35), 1.6, 0.9) for dx in np.linspace(-2.6, 2.9, 10)]
    anvil += [((cb, 15.6), 1.4, 1.5), ((cb, 16.55), 0.95, 1.1)]   # overshooting top
    _blob(ax, anvil, zorder=3.2)
    # hujan di bawah awan
    for x0, w, dens in ((xs[2], 1.2, 6), (cb, 2.0, 10)):
        for xr in np.linspace(x0 - w / 2, x0 + w / 2, dens):
            ax.plot([xr, xr - 0.15], [0.9, 0.15], color="#60A5FA", lw=1.0, zorder=2)
    # updraft
    arrow(ax, (cb - 0.2, 2.2), (cb - 0.2, 11.6), color="#B91C1C", lw=2.2, ms=16, zorder=6)
    halo(ax.text(cb + 0.15, 6.2, "arus naik\n(updraft)", fontsize=8.8, color="#B91C1C", fontweight="bold",
                 zorder=7))
    halo(ax.text(cb + 2.2, 15.25, "anvil (landasan)", fontsize=8.8, color=INK2, va="center", zorder=7))
    halo(ax.text(cb + 0.75, 16.8, "overshooting top", fontsize=8.8, color=INK2, va="center", zorder=7))
    halo(ax.text(xs[2] + 0.9, 0.45, "hujan", fontsize=8.2, color="#1D4ED8", zorder=7))
    halo(ax.text(cb + 1.2, 0.45, "hujan lebat", fontsize=8.2, color="#1D4ED8", zorder=7))

    # tahap perkembangan (atas tiap awan)
    stage = [(xs[0], 2.9, "Cumulus humilis"), (xs[1], 6.4, "Cumulus mediocris /\nawan lapisan menengah"),
             (xs[2], 9.15, "Cumulus congestus\n(tahap tumbuh)"), (cb - 3.3, 11.2, "Cumulonimbus\n(tahap matang)")]
    for x, y, t in stage:
        halo(ax.text(x, y, t, ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=INK, zorder=7))
    # panah perkembangan
    for a, b in ((xs[0], xs[1]), (xs[1], xs[2]), (xs[2], cb)):
        arrow(ax, (a + 0.9, -1.1), (b - 0.9, -1.1), color=INK3, lw=1.2, ms=10, zorder=5).set_clip_on(False)


    # label kelas & BT puncak (di bawah tanah)
    for k, x in enumerate(xs):
        y = -2.75
        ax.add_patch(FancyBboxPatch((x - 1.65, y - 0.75), 3.3, 1.5, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc="white", ec=CLASS_COLORS[k], lw=1.8, clip_on=False, zorder=5))
        ax.add_patch(Rectangle((x - 1.65, y + 0.5), 3.3, 0.25, fc=CLASS_COLORS[k], ec="none", clip_on=False,
                               zorder=6))
        ax.text(x, y - 0.12, f"Kelas {k}: {CLASS_NAMES[k]}\n{CLASS_BT[k]}", ha="center", va="center",
                fontsize=8.6, fontweight="bold", clip_on=False, zorder=7, linespacing=1.4)

    # sumbu
    ax.set_ylabel("Ketinggian (km)", fontsize=10.5)
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.set_xticks([])
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    sec = ax.secondary_yaxis("right", functions=(lambda z: temp_at(z), lambda T: height_at(T)))
    sec.set_yticks([300, 273, 260, 235, 210, 196])
    sec.set_ylabel("Suhu udara lingkungan (K)\nprofil tropis ilustratif, laju penurunan 6,5 K/km", fontsize=10)
    sec.spines["right"].set_color(INK3)

    # pita kelas di kanan (skala BT puncak awan)
    axb = fig.add_axes([0.945, 0.2, 0.018, 0.73])
    axb.set_ylim(0, 18)
    axb.set_xlim(0, 1)
    for lo, hi, k in bands:
        axb.add_patch(Rectangle((0, lo), 1, hi - lo, fc=CLASS_COLORS[k], ec="white", lw=1.5))
        axb.text(1.6, (lo + hi) / 2, f"{k}", ha="left", va="center", fontsize=10, fontweight="bold",
                 color=CLASS_COLORS[k])
    axb.axis("off")
    axb.text(0.5, 18.4, "Kelas", ha="center", fontsize=9, fontweight="bold")

    ax.set_title("Penampang vertikal perkembangan awan konvektif dan ambang suhu kecerahan (BT) puncak awan",
                 loc="left", fontsize=12, fontweight="bold", pad=12)
    fig.text(0.07, 0.025, "Skematik, tidak berskala horizontal. Kelas setiap patch ditentukan oleh BT median "
                          "kanal IR1 (10,4 μm); puncak awan yang lebih tinggi tampak lebih dingin karena berada "
                          "pada lapisan atmosfer yang lebih dingin.", fontsize=8.6, color=INK3)
    save(fig, out_dir, "gambar_2_2_awan_konvektif_bt", dpi, svg)


# ════════════════════════════════════════════════════════════════════════
# 5. GAMBAR 3.1 — BOUNDING BOX & KISI 1×2 PATCH
# ════════════════════════════════════════════════════════════════════════
def _grid_coords():
    """Pusat piksel grid 0,05° yang lolos crop fc3 (lintang menurun, seperti JAXA)."""
    lat_all = np.round(np.arange(60.0, -60.0001, -GRID_RES), 2)
    lon_all = np.round(np.arange(80.0, 200.0001, GRID_RES), 2)
    lat = lat_all[(lat_all >= LAT_MIN) & (lat_all <= LAT_MAX)]
    lon = lon_all[(lon_all >= LON_MIN) & (lon_all <= LON_MAX)]
    return lat, lon


def _coastlines(bbox):
    try:
        import cartopy.io.shapereader as shpreader
        from shapely.geometry import box as sbox
    except Exception:  # noqa: BLE001
        return []
    out = []
    bb = sbox(*bbox)

    def flat(g):
        if g.is_empty:
            return
        if g.geom_type in ("LineString", "LinearRing"):
            yield np.asarray(g.coords)
        elif g.geom_type == "Polygon":
            yield np.asarray(g.exterior.coords)
        elif hasattr(g, "geoms"):
            for s in g.geoms:
                yield from flat(s)

    for kind, (res, cat, name) in (("coast", ("10m", "physical", "coastline")),
                                   ("prov", ("10m", "cultural", "admin_1_states_provinces_lines"))):
        try:
            path = shpreader.natural_earth(resolution=res, category=cat, name=name)
            for g in shpreader.Reader(path).geometries():
                if g.intersects(bb):
                    for arr in flat(g.intersection(bb)):
                        if len(arr) > 1:
                            out.append((kind, arr[:, :2]))
        except Exception:  # noqa: BLE001
            continue
    return out


def fig_3_1(out_dir, dpi, svg, coast=True):
    lat, lon = _grid_coords()
    h, w = len(lat), len(lon)
    n_rows, n_cols = h // PATCH, w // PATCH
    x0, x1 = lon[0] - GRID_RES / 2, lon[-1] + GRID_RES / 2
    y0, y1 = lat[-1] - GRID_RES / 2, lat[0] + GRID_RES / 2   # selatan, utara

    fig, ax = plt.subplots(figsize=(12.5, 7.4))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.2)
    ax.set_xlim(x0 - 0.25, x1 + 0.25)
    ax.set_ylim(y0 - 0.32, y1 + 0.3)
    ax.set_aspect("equal")
    ax.set_facecolor("white")

    # area crop + garis piksel tipis
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=SOFT, ec="none", zorder=0))
    for xv in np.arange(x0, x1 + 1e-6, GRID_RES):
        ax.plot([xv, xv], [y0, y1], color="#E2E8F0", lw=0.3, zorder=1)
    for yv in np.arange(y0, y1 + 1e-6, GRID_RES):
        ax.plot([x0, x1], [yv, yv], color="#E2E8F0", lw=0.3, zorder=1)

    # sisa tepi (tidak membentuk patch utuh)
    px1 = x0 + n_cols * PATCH * GRID_RES
    py0 = y1 - n_rows * PATCH * GRID_RES
    ax.add_patch(Rectangle((px1, y0), x1 - px1, y1 - y0, fc="none", ec=INK3, hatch="////", lw=0, zorder=2))
    ax.add_patch(Rectangle((x0, y0), px1 - x0, py0 - y0, fc="none", ec=INK3, hatch="////", lw=0, zorder=2))

    # patch
    zone_col = {0: "#0B63B6", 1: "#B45309"}
    zone_fill = {0: "#DBEAFE", 1: "#FEF3C7"}
    for ci in range(n_cols):
        for ri in range(n_rows):
            pxa = x0 + ci * PATCH * GRID_RES
            pya = y1 - (ri + 1) * PATCH * GRID_RES
            lat_c = lat[ri * PATCH] - (PATCH // 2) * GRID_RES
            lon_c = lon[ci * PATCH] + (PATCH // 2) * GRID_RES
            zone = 0 if lon_c < ZONE_SPLIT_LON else 1
            ax.add_patch(Rectangle((pxa, pya), PATCH * GRID_RES, PATCH * GRID_RES, fc=zone_fill[zone], alpha=0.75,
                                   ec=zone_col[zone], lw=2.4, zorder=3))
            ax.plot(lon_c, lat_c, marker="+", ms=13, mew=2.2, color=zone_col[zone], zorder=8)
            ns_km = PATCH * GRID_RES * KM_PER_DEG
            ew_km = PATCH * GRID_RES * KM_PER_DEG * np.cos(np.radians(abs(lat_c)))
            title = "Patch 1 — Zona Barat" if zone == 0 else "Patch 2 — Zona Timur"
            t = ax.text(lon_c, lat_c - 0.42, f"{title}\npusat {dec(abs(lat_c))}°LS; {dec(lon_c)}°BT\n"
                                            f"32×32 piksel ≈ {ew_km:.0f} × {ns_km:.0f} km",
                        ha="center", va="top", fontsize=9.3, fontweight="bold", color=zone_col[zone], zorder=9,
                        linespacing=1.35)
            halo(t, 3.5)

    # batas zona
    ax.plot([ZONE_SPLIT_LON, ZONE_SPLIT_LON], [py0, y1 + 0.1], color="#B91C1C", lw=1.6, ls=(0, (6, 3)), zorder=6)
    halo(ax.text(ZONE_SPLIT_LON + 0.03, y1 + 0.16, "batas zona 106,4°BT", color="#B91C1C", fontsize=9,
                 fontweight="bold", va="center", zorder=9))

    # garis pantai opsional
    if coast:
        for kind, arr in _coastlines((x0 - 0.3, y0 - 0.4, x1 + 0.3, y1 + 0.4)):
            if kind == "coast":
                ax.plot(arr[:, 0], arr[:, 1], color=INK, lw=0.9, zorder=7)
            else:
                ax.plot(arr[:, 0], arr[:, 1], color=INK3, lw=0.8, ls=(0, (4, 2)), zorder=7)

    # kota acuan
    for name, la, lo, show in REF_PLACES:
        if not (x0 <= lo <= x1 and y0 <= la <= y1):
            continue
        ax.plot(lo, la, "o", ms=4.5, mfc=INK, mec="white", mew=1.0, zorder=10)
        if True:  # semua kota diberi label pada peta kisi
            halo(ax.text(lo + 0.035, la + 0.035, name, fontsize=8.6, color=INK, zorder=10), 2.8)

    # bounding box & dimensi
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK, lw=1.8, zorder=11))
    dim_kw = dict(arrowstyle="<->", mutation_scale=10, color=INK2, lw=1.0)
    ax.add_patch(FancyArrowPatch((x0, y0 - 0.17), (x1, y0 - 0.17), **dim_kw))
    halo(ax.text((x0 + x1) / 2, y0 - 0.2, f"{w} piksel × 0,05° = {dec(w * GRID_RES)}° bujur", ha="center", va="top",
                 fontsize=9, color=INK2))
    ax.add_patch(FancyArrowPatch((x1 + 0.12, y0), (x1 + 0.12, y1), **dim_kw))
    halo(ax.text(x1 + 0.16, (y0 + y1) / 2, f"{h} piksel\n= {dec(h * GRID_RES)}°", ha="left", va="center",
                 fontsize=9, color=INK2))
    # keterangan sisa tepi
    rem_c, rem_r = w - n_cols * PATCH, h - n_rows * PATCH
    halo(ax.text((px1 + x1) / 2, y1 - 0.05, f"sisa tepi {rem_c} kolom\n(tidak dianalisis)", ha="center", va="top",
                 fontsize=8.2, color=INK2, zorder=9, linespacing=1.3))
    halo(ax.text((x0 + px1) / 2, (y0 + py0) / 2, f"sisa tepi {rem_r} baris (tidak dianalisis)", ha="center",
                 va="center", fontsize=8.5, color=INK2, zorder=9))

    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{dec(v, 1)}°BT"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{dec(abs(v), 1)}°LS"))
    ax.tick_params(labelsize=9)
    for s in ax.spines.values():
        s.set_color(LINE)
    ax.set_title(f"Bounding box wilayah kajian ({dec(abs(LAT_MAX))}–{dec(abs(LAT_MIN))}°LS; "
                 f"{dec(LON_MIN)}–{dec(LON_MAX)}°BT) dan kisi non-tumpang tindih {n_rows}×{n_cols} patch",
                 loc="left", fontsize=12, fontweight="bold", pad=12)

    handles = [Patch(fc="#DBEAFE", ec="#0B63B6", lw=2, label="Patch zona barat (pusat < 106,4°BT)"),
               Patch(fc="#FEF3C7", ec="#B45309", lw=2, label="Patch zona timur (pusat ≥ 106,4°BT)"),
               Patch(fc=SOFT, ec=INK3, hatch="////", label="Piksel sisa tepi (tidak membentuk patch 32×32)"),
               Line2D([], [], marker="+", ls="none", color=INK, ms=10, mew=2, label="Pusat patch"),
               Line2D([], [], marker="o", ls="none", mfc=INK, mec="white", ms=6, label="Kota acuan")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.035), ncol=3, frameon=False,
               fontsize=9, columnspacing=1.6)
    fig.text(0.08, 0.005, f"Grid produk JAXA P-Tree 0,05° → hasil crop {h} × {w} piksel. Pusat patch dihitung "
                          "seperti fc3_inference.py. Batas bounding box mengikuti konstanta kode (LAT_MIN/LAT_MAX, "
                          "LON_MIN/LON_MAX).", fontsize=8.2, color=INK3)
    save(fig, out_dir, "gambar_3_1_peta_kisi_jabar", dpi, svg)


# ════════════════════════════════════════════════════════════════════════
# 6. GAMBAR 3.2 — USE CASE DIAGRAM
# ════════════════════════════════════════════════════════════════════════
def _actor(ax, x, y, label, s=1.0):
    ax.add_patch(Circle((x, y + 0.95 * s), 0.27 * s, fc="white", ec=INK, lw=1.6, zorder=5))
    ax.plot([x, x], [y + 0.68 * s, y - 0.15 * s], color=INK, lw=1.6, zorder=5)
    ax.plot([x - 0.48 * s, x + 0.48 * s], [y + 0.42 * s, y + 0.42 * s], color=INK, lw=1.6, zorder=5)
    ax.plot([x - 0.42 * s, x, x + 0.42 * s], [y - 0.85 * s, y - 0.15 * s, y - 0.85 * s], color=INK, lw=1.6, zorder=5)
    ax.text(x, y - 1.05 * s, label, ha="center", va="top", fontsize=10, fontweight="bold", linespacing=1.3)


def _usecase(ax, x, y, text, code, w=3.45, h=1.0, fc="white", ec=INK2, code_below=False):
    ax.add_patch(Ellipse((x, y), w, h, fc=fc, ec=ec, lw=1.4, zorder=4))
    ax.text(x, y + 0.02, text, ha="center", va="center", fontsize=8.9, zorder=6, linespacing=1.25)
    if code_below:
        ax.text(x, y - h / 2 - 0.06, code, ha="center", va="top", fontsize=7.6, color=INK3, fontweight="bold",
                zorder=6)
    else:
        ax.text(x - w / 2 + 0.2, y + h / 2 - 0.02, code, ha="left", va="bottom", fontsize=7.6, color=INK3,
                fontweight="bold", zorder=6)
    return (x, y, w, h)


def _edge_point(uc, toward):
    """Titik pada tepi elips use case ke arah titik `toward`."""
    x, y, w, h = uc
    dx, dy = toward[0] - x, toward[1] - y
    t = 1.0 / np.sqrt((dx / (w / 2)) ** 2 + (dy / (h / 2)) ** 2)
    return (x + dx * t, y + dy * t)


def fig_3_2(out_dir, dpi, svg):
    fig, ax = plt.subplots(figsize=(13.5, 9.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set_xlim(0, 18.0)
    ax.set_ylim(-0.6, 11.2)
    ax.set_aspect("equal")
    ax.axis("off")

    # batas sistem
    bx0, bx1, by0, by1 = 3.1, 14.9, 0.75, 10.95
    ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fc="#FBFDFF", ec=INK, lw=1.6, zorder=1))
    ax.text((bx0 + bx1) / 2, by1 - 0.28, "Sistem Pemantauan Awan Konvektif Jawa Barat", ha="center", va="top",
            fontsize=12, fontweight="bold")
    ax.text((bx0 + bx1) / 2, by1 - 0.72, "(dashboard Streamlit · app.py + fc3_inference.py)", ha="center", va="top",
            fontsize=9, color=INK3)

    # aktor
    a1 = (1.55, 5.6)
    a2 = (16.4, 5.6)
    _actor(ax, *a1, "Masyarakat Umum\n(pengguna utama)")
    _actor(ax, *a2, "Peneliti / Penguji\n(mode teknis)")

    # use case — kolom kiri (Masyarakat Umum)
    # tata letak busur cekung menghadap aktor agar garis asosiasi tidak memotong elips lain
    left = [
        _usecase(ax, 5.1, 8.75, "Melihat peta pemantauan\nawan otomatis (auto-load)", "UC-01"),
        _usecase(ax, 5.4, 7.05, "Memilih skenario /\nwaktu pengamatan", "UC-02"),
        _usecase(ax, 5.4, 5.35, "Membaca status & penjelasan\nkondisi awan per zona", "UC-03"),
        _usecase(ax, 5.1, 3.65, "Mengunduh ringkasan\nlaporan", "UC-04"),
    ]
    # use case — kolom kanan (Peneliti / Penguji)
    rw = 3.75
    right = [
        _usecase(ax, 12.75, 9.05, "Mengunggah berkas\ncitra NetCDF (.nc)", "UC-05", w=rw),
        _usecase(ax, 11.75, 7.6, "Memilih arsitektur CNN\n(ResNet-50/VGG-16/MobileNetV2)", "UC-06", w=rw,
                 code_below=True),
        _usecase(ax, 11.5, 6.15, "Mengatur threshold &\nmelihat peta Grad-CAM", "UC-07", w=rw),
        _usecase(ax, 11.5, 4.7, "Melihat statistik &\ndetail patch", "UC-08", w=rw),
        _usecase(ax, 11.75, 3.25, "Melihat evaluasi\nkomparatif model", "UC-09", w=rw),
        _usecase(ax, 12.75, 1.8, "Menganalisis konsistensi\nlintas sampel", "UC-10", w=rw),
    ]
    # use case bersama (include)
    inc = _usecase(ax, 8.55, 8.0, "Menjalankan inferensi\nmodel CNN", "UC-11", w=2.7, h=1.05, fc="#F1F5F9",
                   code_below=True)

    # asosiasi aktor
    s1 = (a1[0] + 0.55, a1[1] + 0.3)
    s2 = (a2[0] - 0.55, a2[1] + 0.3)
    for uc in left:
        p = _edge_point(uc, s1)
        ax.plot([s1[0], p[0]], [s1[1], p[1]], color=INK2, lw=1.1, zorder=3)
    for uc in right:
        p = _edge_point(uc, s2)
        ax.plot([s2[0], p[0]], [s2[1], p[1]], color=INK2, lw=1.1, zorder=3)

    # «include»
    for src in (left[0], left[1], right[0], right[1]):
        p0 = _edge_point(src, inc[:2])
        p1 = _edge_point(inc, src[:2])
        arrow(ax, p0, p1, color=INK3, lw=1.1, style="->", ms=13, ls=(0, (4, 3)), zorder=3)
        mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        halo(ax.text(mx, my + 0.12, "«include»", fontsize=8, color=INK3, ha="center", va="bottom", style="italic",
                     zorder=7), 3)

    # generalisasi aktor: Peneliti → Masyarakat Umum (jalur di bawah batas sistem)
    gy = 0.15
    ax.plot([a2[0], a2[0], a1[0], a1[0]], [a2[1] - 2.25, gy, gy, a1[1] - 2.32], color=INK, lw=1.2, zorder=2)
    ax.add_patch(Polygon([[a1[0], a1[1] - 2.06], [a1[0] - 0.2, a1[1] - 2.42], [a1[0] + 0.2, a1[1] - 2.42]],
                         closed=True, fc="white", ec=INK, lw=1.2, zorder=4))
    halo(ax.text((a1[0] + a2[0]) / 2, gy - 0.12, "generalisasi: Peneliti / Penguji juga dapat menjalankan seluruh use case "
                                 "Masyarakat Umum", ha="center", va="top", fontsize=8.6, color=INK2))
    save(fig, out_dir, "gambar_3_2_use_case", dpi, svg)


# ════════════════════════════════════════════════════════════════════════
# 7. MAIN
# ════════════════════════════════════════════════════════════════════════
FIGS = {"2_1": fig_2_1, "2_2": fig_2_2, "3_1": fig_3_1, "3_2": fig_3_2}


def main():
    ap = argparse.ArgumentParser(description="Hasilkan gambar ilustrasi skripsi (PNG 300 DPI).")
    ap.add_argument("--out", default="gambar", help="folder keluaran (default: ./gambar)")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--only", nargs="*", choices=list(FIGS), help="hanya gambar tertentu, mis. --only 2_1 3_2")
    ap.add_argument("--svg", action="store_true", help="simpan juga versi vektor .svg")
    ap.add_argument("--no-coast", action="store_true", help="Gambar 3.1 tanpa garis pantai (cartopy)")
    args = ap.parse_args()

    setup_style()
    out = Path(args.out)
    print(f"Menyimpan ke: {out.resolve()}")
    for key in args.only or FIGS:
        if key == "3_1":
            fig_3_1(out, args.dpi, args.svg, coast=not args.no_coast)
        else:
            FIGS[key](out, args.dpi, args.svg)
    print("Selesai.")


if __name__ == "__main__":
    main()