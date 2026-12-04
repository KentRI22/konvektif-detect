from __future__ import annotations

import base64
import io
import shutil
import tempfile
from datetime import timedelta
from html import escape
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import font_manager
from matplotlib import patheffects as pe
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator, NullFormatter

# ════════════════════════════════════════════════════════════════════════
# 1. KONFIGURASI HALAMAN
# ════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Konvektif Detect — Himawari-9 IR1 Command Center",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Backend inferensi (FC3). Gagal import = pesan jelas, bukan traceback.
try:
    import fc3_inference as fc3
except Exception as e:  # noqa: BLE001
    st.error(
        f"Gagal mengimpor `fc3_inference.py`: **{type(e).__name__}: {e}**\n\n"
        "Pastikan dependensi terpasang: `pip install -r requirements.txt`, "
        "dan `fc3_inference.py` berada satu folder dengan `app.py`."
    )
    st.stop()

# `use_container_width` deprecated di Streamlit baru -> `width="stretch"`.
# Versi di bawah 1.52 tetap memakai kwarg lama yang pasti didukung.
_ST_VER = tuple(int(x) for x in st.__version__.split(".")[:2] if x.isdigit())
STRETCH = {"width": "stretch"} if _ST_VER >= (1, 52) else {"use_container_width": True}

# ════════════════════════════════════════════════════════════════════════
# 2. KONSTANTA APLIKASI
# ════════════════════════════════════════════════════════════════════════
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"          # best_<arch>.pth + best_arch.txt
SAMPLE_DIR = BASE_DIR / "sample_data"    # file .nc sampel
FONT_DIR = BASE_DIR / "assets" / "fonts"  # opsional: .ttf untuk font figure

PS = fc3.PATCH_SIZE
LABEL_NAMES = fc3.LABEL_NAMES

# Palet spektral UI (hanya tampilan; fc3.LABEL_COLORS di backend tidak diubah).
CLASS_COLORS = {0: "#10B981", 1: "#38BDF8", 2: "#F59E0B", 3: "#F43F5E"}
CLASS_EMOJI = {0: "🟢", 1: "🔵", 2: "🟠", 3: "🔴"}
SHORT_NAMES = {0: "Low / Clear", 1: "Mid-level", 2: "Mod. Conv", 3: "Deep Conv"}

SENSOR_TAG = "HIMAWARI-9 AHI • BAND 13 • 10.4 μm"

ARCH_OPTIONS = {"ResNet-50": "resnet50", "VGG-16": "vgg16", "MobileNetV2": "mobilenet_v2"}
ARCH_DISPLAY = {v: k for k, v in ARCH_OPTIONS.items()}

# Metrik evaluasi hasil training (persen). None = belum diisi (tampil "—").
# params_m = jumlah parameter (juta) dengan head 4 kelas, dihitung dari arsitekturnya.
MODEL_SPECS = {
    "resnet50":     {"accuracy": 91.67, "precision": 90.00, "recall": 89.00, "f1": 88.66, "params_m": 23.52},
    "vgg16":        {"accuracy": 91.67, "precision": 89.00, "recall": 89.00, "f1": 88.81, "params_m": 134.28},
    "mobilenet_v2": {"accuracy": 84.03, "precision": 78.00, "recall": 82.00, "f1": 78.70, "params_m": 2.23},
}
# Jumlah sampel test set. Bila diisi (int), tabel & grafik menampilkan interval
# kepercayaan 95% (Wilson) untuk akurasi. Biarkan None bila belum yakin.
TEST_N = 144

# Status siaga INDIKATIF berdasarkan % patch Deep Convection pada satu citra.
# Ambang ini bukan standar BMKG/WMO — sesuaikan dengan kebutuhan skripsi Anda.
ALERT_LEVELS = [  # (batas bawah %, status, warna) — dicek dari atas ke bawah
    (15.0, "Siaga Tinggi", "#F43F5E"),
    (5.0, "Siaga", "#FB923C"),
    (0.0, "Waspada", "#F59E0B"),
]
NORMAL_STATUS = ("Normal", "#10B981")

NAV_ITEMS = ["Peta Distribusi Spasial", "Statistik Detail", "Metrik Komparatif"]
PAGE_COPY = {
    "Peta Distribusi Spasial": ("Peta Distribusi Spasial Awan Konvektif",
                                "Klasifikasi patch 32×32 px berbasis CNN · Provinsi Jawa Barat"),
    "Statistik Detail": ("Statistik Detail Hasil Deteksi",
                         "Komposisi kelas, zona bujur, dan rincian setiap patch"),
    "Metrik Komparatif": ("Evaluasi Komparatif Arsitektur CNN",
                          "Transfer learning ResNet-50 · VGG-16 · MobileNetV2"),
}

# ── Token visual figure (Matplotlib OO) ─────────────────────────────────
FIG_DPI = 140
FIG_BG = "#0A1223"          # sama dengan latar .figframe di CSS
AX_BG = "#060C19"
SPINE = "#1C2944"
GRID = (0.22, 0.74, 0.97, 0.14)
GRID_MINOR = (0.58, 0.64, 0.72, 0.06)
TXT_HI, TXT, TXT_DIM = "#F1F5F9", "#CBD5E1", "#7C8BA3"
NODATA_BG, NODATA_HATCH = "#0B1324", "#22304F"
ISO_K, ISO_C = 235.0, "#F8FAFC"
BT_VMIN, BT_VMAX = 190.0, 310.0
BT_CMAP, CAM_CMAP = "inferno_r", "turbo"

# Font figure: pakai Plus Jakarta Sans / JetBrains Mono bila terpasang (atau
# diletakkan di assets/fonts/), selain itu jatuh ke DejaVu.
if FONT_DIR.is_dir():
    for _f in [*FONT_DIR.glob("*.ttf"), *FONT_DIR.glob("*.otf")]:
        try:
            font_manager.fontManager.addfont(str(_f))
        except Exception:  # noqa: BLE001
            pass


def _pick_font(candidates, fallback):
    names = {f.name for f in font_manager.fontManager.ttflist}
    return next((c for c in candidates if c in names), fallback)


SANS = _pick_font(["Plus Jakarta Sans", "Space Grotesk", "Inter"], "DejaVu Sans")
MONO = _pick_font(["JetBrains Mono"], "DejaVu Sans Mono")
mpl.rcParams.update({
    "font.family": SANS,
    "text.color": TXT,
    "axes.labelcolor": TXT_DIM,
    "axes.edgecolor": SPINE,
    "axes.titleweight": 600,
    "xtick.color": TXT_DIM,
    "ytick.color": TXT_DIM,
    "axes.unicode_minus": False,
    "hatch.linewidth": 0.6,
})

# ════════════════════════════════════════════════════════════════════════
# 3. CSS — "ORBITAL TELEMETRY & ATMOSPHERIC GLASS"
# ════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
  --bg: #040812;
  --glass: rgba(13, 22, 42, 0.72);
  --edge: rgba(56, 189, 248, 0.22);
  --sky: #38BDF8; --emerald: #10B981; --amber: #F59E0B; --crimson: #F43F5E;
  --hi: #F8FAFC; --txt: #E2E8F0; --dim: #94A3B8; --mute: #64748B; --faint: #334155;
  --sans: 'Plus Jakarta Sans', 'Space Grotesk', system-ui, -apple-system, 'Segoe UI', sans-serif;
  --mono: 'JetBrains Mono', ui-monospace, 'SFMono-Regular', Menlo, Consolas, monospace;
}

/* ── Kanvas atmosfer ─────────────────────────────── */
.stApp {
  background:
    radial-gradient(1100px 560px at 88% -12%, rgba(56,189,248,0.11), transparent 62%),
    radial-gradient(900px 520px at -8% 108%, rgba(244,63,94,0.07), transparent 60%),
    radial-gradient(760px 420px at 45% 38%, rgba(16,185,129,0.035), transparent 70%),
    var(--bg);
  color: var(--txt);
  font-family: var(--sans);
}
.stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea, .stApp button,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp [data-testid="stMarkdownContainer"] {
  font-family: var(--sans);
}
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1640px; }
footer { visibility: hidden; }

/* ── Sidebar: dark cockpit rail ──────────────────── */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #050A16 0%, #081124 52%, #050A16 100%);
  border-right: 1px solid rgba(56,189,248,0.14);
}
[data-testid="stSidebar"] > div:first-child { background: transparent; }
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 0.5rem; }
[data-testid="stSidebar"] label p { font-size: 12px; color: var(--dim); }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] [role="radiogroup"] > label {
  padding: 7px 10px; border-radius: 9px; border: 1px solid transparent; margin: 0;
  transition: background .15s ease, border-color .15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] > label:hover { background: rgba(56,189,248,0.05); }
[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
  background: rgba(56,189,248,0.09); border-color: rgba(56,189,248,0.32);
}
[data-testid="stSidebar"] [role="radiogroup"] > label p { color: var(--txt); font-size: 13px; }
[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: rgba(13,22,42,0.85); border-color: rgba(56,189,248,0.18);
}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
  background: rgba(13,22,42,0.7); border: 1px dashed rgba(56,189,248,0.32); border-radius: 10px;
}
[data-testid="stSidebar"] button[kind="primary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #38BDF8 0%, #0EA5E9 55%, #10B981 100%);
  border: 0; box-shadow: 0 10px 28px -12px rgba(56,189,248,0.85);
}
[data-testid="stSidebar"] button[kind="primary"] p,
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p {
  color: #03101E !important; font-weight: 700; letter-spacing: .02em;
}
[data-testid="stSidebar"] button[kind="secondary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] .stDownloadButton button {
  background: rgba(13,22,42,0.85); border: 1px solid rgba(56,189,248,0.2);
}
[data-testid="stSidebar"] .stDownloadButton button p { color: var(--txt); }

.brand { display: flex; align-items: center; gap: 12px; padding: 14px 4px 16px;
         border-bottom: 1px solid rgba(56,189,248,0.12); margin-bottom: 6px; }
.brand-mark { width: 34px; height: 34px; border-radius: 50%; position: relative; flex: none;
              border: 1px solid rgba(56,189,248,0.5);
              background: radial-gradient(circle at 50% 50%, #38BDF8 0 3px, rgba(56,189,248,0.12) 4px, transparent 70%); }
.brand-mark::after { content: ""; position: absolute; width: 6px; height: 6px; border-radius: 50%;
                     background: #F43F5E; box-shadow: 0 0 8px #F43F5E; top: -3px; left: 14px;
                     transform-origin: 3px 20px; animation: orbit 6s linear infinite; }
@keyframes orbit { to { transform: rotate(360deg); } }
.brand-name { font-family: var(--mono); font-weight: 700; font-size: 14px; letter-spacing: .12em; color: var(--hi); }
.brand-name span { color: var(--sky); }
.brand-sub { font-size: 11px; color: var(--mute); margin-top: 2px; }
.rail-h { font-family: var(--mono); font-size: 10.5px; letter-spacing: .18em; color: var(--sky);
          text-transform: uppercase; margin: 20px 0 8px; display: flex; align-items: center; gap: 8px; }
.rail-h b { color: var(--faint); font-weight: 500; }
.rail-h::after { content: ""; flex: 1; height: 1px; background: linear-gradient(90deg, rgba(56,189,248,0.35), transparent); }
.rail-sys { font-family: var(--mono); font-size: 11px; color: var(--mute); line-height: 1.9; }
.rail-sys .row { display: flex; justify-content: space-between; gap: 8px; }
.rail-sys .v { color: var(--txt); }
.dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 7px; vertical-align: 1px; }

/* ── Kartu kaca ──────────────────────────────────── */
.glass {
  position: relative; background: var(--glass);
  backdrop-filter: blur(16px) saturate(140%); -webkit-backdrop-filter: blur(16px) saturate(140%);
  border-radius: 16px; padding: 20px 22px; margin-bottom: 18px;
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.035), 0 24px 48px -28px rgba(0,0,0,0.9);
}
.glass::before {
  content: ""; position: absolute; inset: 0; border-radius: inherit; padding: 1px; pointer-events: none;
  background: linear-gradient(135deg, rgba(56,189,248,0.42), rgba(56,189,248,0.10) 38%,
                              rgba(148,163,184,0.06) 62%, rgba(244,63,94,0.22));
  -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0);
  -webkit-mask-composite: xor; mask-composite: exclude;
}
.glass.alert-high { animation: glowCrimson 2.8s ease-in-out infinite; }
@keyframes glowCrimson {
  0%, 100% { box-shadow: 0 0 0 1px rgba(244,63,94,0.30), 0 0 26px -6px rgba(244,63,94,0.45); }
  50%      { box-shadow: 0 0 0 1px rgba(244,63,94,0.55), 0 0 44px -4px rgba(244,63,94,0.70); }
}
.panel-head { display: flex; justify-content: space-between; align-items: flex-end; gap: 14px; margin-bottom: 14px; }
.panel-kicker { font-family: var(--mono); font-size: 10px; letter-spacing: .18em; color: var(--sky);
                text-transform: uppercase; margin-bottom: 5px; }
.panel-title { font-size: 15px; font-weight: 700; letter-spacing: -.01em; color: #F1F5F9; }
.panel-meta { font-family: var(--mono); font-size: 11px; color: var(--mute); text-align: right;
              font-variant-numeric: tabular-nums; }
.note { font-size: 11.5px; color: var(--mute); line-height: 1.6; margin-top: 12px; }
.note code, .tile code { font-family: var(--mono); font-size: 11px; color: var(--dim);
                         background: rgba(148,163,184,0.08); padding: 1px 5px; border-radius: 4px; }
.figframe { background: #0A1223; border: 1px solid rgba(56,189,248,0.10); border-radius: 12px; padding: 10px; }
.figframe img { width: 100%; display: block; border-radius: 6px; }
.mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }

/* ── Telemetry banner ────────────────────────────── */
.tb-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 24px; flex-wrap: wrap; }
.tb-brand { font-family: var(--mono); font-size: 10.5px; letter-spacing: .24em; color: var(--sky); text-transform: uppercase; }
.tb-title { font-size: 28px; font-weight: 800; letter-spacing: -.02em; color: var(--hi); margin: 8px 0 4px; line-height: 1.12; }
.tb-sub { font-size: 13px; color: var(--dim); }
.tb-clock { text-align: right; }
.tb-clock .k { font-family: var(--mono); font-size: 10px; letter-spacing: .18em; color: var(--mute); text-transform: uppercase; }
.tb-clock .v { font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 22px; font-weight: 600;
               color: var(--hi); letter-spacing: -.01em; margin-top: 4px; }
.tb-clock .s { font-family: var(--mono); font-size: 11px; color: var(--dim); margin-top: 2px; }
.tb-strip { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; padding-top: 14px;
            border-top: 1px solid rgba(56,189,248,0.10); }
.chip { font-family: var(--mono); font-size: 11px; letter-spacing: .04em; color: #CBD5E1;
        background: rgba(4,8,18,0.62); border: 1px solid rgba(148,163,184,0.14);
        padding: 6px 11px; border-radius: 8px; display: inline-flex; align-items: center; gap: 8px; white-space: nowrap;
        font-variant-numeric: tabular-nums; }
.chip .k { color: var(--mute); }
.pulse { width: 8px; height: 8px; border-radius: 50%; position: relative; flex: none; }
.pulse::after { content: ""; position: absolute; inset: -4px; border-radius: 50%; border: 1.5px solid currentColor;
                animation: ping 1.8s cubic-bezier(0,0,.2,1) infinite; }
@keyframes ping { 0% { transform: scale(.6); opacity: .9; } 100% { transform: scale(2.3); opacity: 0; } }

/* ── KPI bento ───────────────────────────────────── */
.kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 16px; margin-bottom: 18px; }
@media (max-width: 1150px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.kpi { overflow: hidden; padding: 20px 20px 16px; margin-bottom: 0; }
.kpi::after { content: ""; position: absolute; top: 0; left: 0; right: 0; height: 3px;
              background: var(--accent); box-shadow: 0 0 18px var(--accent); }
.kpi-label { font-family: var(--mono); font-size: 10.5px; letter-spacing: .14em; text-transform: uppercase; color: var(--dim);
             display: flex; justify-content: space-between; gap: 8px; }
.kpi-label i { font-style: normal; color: var(--faint); }
.kpi-val { font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 38px; font-weight: 700;
           letter-spacing: -.03em; color: var(--hi); line-height: 1.05; margin: 12px 0 8px; white-space: nowrap;
           overflow: hidden; text-overflow: ellipsis; }
.kpi-val small { font-size: 14px; color: var(--dim); font-weight: 500; margin-left: 6px; letter-spacing: 0; }
.kpi-val.word { font-family: var(--sans); font-size: 28px; letter-spacing: -.02em; margin-top: 16px; }
.kpi-sub { font-size: 12px; color: var(--dim); display: flex; flex-wrap: wrap; gap: 4px 12px; }
.kpi-sub .mono { color: #CBD5E1; }
.meter { height: 5px; background: rgba(148,163,184,0.12); border-radius: 4px; overflow: hidden; margin: 2px 0 10px; }
.meter > i { display: block; height: 100%; border-radius: 4px; }
.pill { font-family: var(--mono); font-size: 10.5px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
        padding: 3px 9px; border-radius: 999px; border: 1px solid; display: inline-flex; align-items: center; gap: 6px; }

/* ── Distribusi kelas ────────────────────────────── */
.stack { display: flex; height: 12px; border-radius: 6px; overflow: hidden; gap: 2px; margin: 2px 0 18px;
         background: rgba(148,163,184,0.08); }
.stack > i { display: block; height: 100%; }
.drow { margin-bottom: 14px; }
.drow-top { display: flex; justify-content: space-between; align-items: center; gap: 10px; font-size: 12.5px; margin-bottom: 6px; }
.drow-name { color: var(--txt); font-weight: 500; display: flex; align-items: center; gap: 8px; }
.drow-val { font-family: var(--mono); font-variant-numeric: tabular-nums; color: var(--hi); font-size: 12px; }
.drow-val span { color: var(--mute); }
.sw { width: 10px; height: 10px; border-radius: 3px; flex: none; }
.track { background: rgba(148,163,184,0.10); border-radius: 5px; height: 6px; overflow: hidden; }
.track > i { display: block; height: 100%; border-radius: 5px; }

/* ── Baris statistik & tile metadata ─────────────── */
.srow { display: flex; justify-content: space-between; gap: 14px; padding: 9px 0; border-bottom: 1px dashed rgba(148,163,184,0.12); }
.srow:last-child { border-bottom: none; }
.sk { font-size: 12.5px; color: var(--dim); }
.sv { font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 12.5px; color: var(--txt);
      text-align: right; word-break: break-all; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; margin-top: 14px; }
.tile { background: rgba(4,8,18,0.55); border: 1px solid rgba(148,163,184,0.12); border-radius: 10px; padding: 11px 13px; }
.tile .k { font-family: var(--mono); font-size: 9.5px; letter-spacing: .14em; text-transform: uppercase; color: var(--mute); }
.tile .v { font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 15px; font-weight: 600; color: var(--hi); margin-top: 5px; }
.tile .s { font-size: 11px; color: var(--mute); margin-top: 3px; line-height: 1.45; }
.legend { display: flex; flex-wrap: wrap; gap: 8px 18px; font-size: 12px; color: var(--dim); margin-top: 14px; line-height: 1.5; }
.legend b { color: var(--txt); font-weight: 600; }

/* ── Tabel data ──────────────────────────────────── */
.tscroll { overflow-x: auto; }
.dtable { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 13px; }
.dtable th { text-align: left; font-family: var(--mono); font-size: 10px; letter-spacing: .13em; text-transform: uppercase;
             color: var(--mute); font-weight: 500; padding: 10px 14px; border-bottom: 1px solid rgba(56,189,248,0.18);
             white-space: nowrap; }
.dtable td { padding: 12px 14px; border-bottom: 1px solid rgba(148,163,184,0.08); color: #CBD5E1; vertical-align: middle; }
.dtable td.n { font-family: var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap; }
.dtable tr:last-child td { border-bottom: none; }
.dtable tr.best td { background: linear-gradient(90deg, rgba(244,63,94,0.11), rgba(56,189,248,0.035)); color: var(--hi); }
.dtable tr.best td:first-child { box-shadow: inset 3px 0 0 #F43F5E; }
.badge { font-family: var(--mono); font-size: 9.5px; letter-spacing: .14em; font-weight: 700; color: #FFE4E6;
         background: rgba(244,63,94,0.18); border: 1px solid rgba(244,63,94,0.6); padding: 3px 8px; border-radius: 999px;
         margin-left: 8px; box-shadow: 0 0 14px -2px rgba(244,63,94,0.65); text-transform: uppercase; vertical-align: 1px; }
.cellbar { display: flex; align-items: center; gap: 10px; min-width: 160px; }
.cellbar .track { flex: 1; }
.cellbar .v { font-family: var(--mono); font-variant-numeric: tabular-nums; min-width: 64px; text-align: right; color: var(--hi); }
.top { color: var(--amber); font-size: 10px; margin-left: 3px; }
.dim { color: #475569; }
.ok { color: var(--emerald); }

/* ── Empty state ─────────────────────────────────── */
.steps { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
@media (max-width: 1000px) { .steps { grid-template-columns: 1fr; } }
.step { background: rgba(4,8,18,0.55); border: 1px solid rgba(148,163,184,0.12); border-radius: 12px; padding: 16px; }
.step .no { font-family: var(--mono); font-size: 11px; color: var(--sky); letter-spacing: .16em; }
.step .t { font-size: 14px; font-weight: 700; color: var(--hi); margin: 8px 0 4px; }
.step .d { font-size: 12.5px; color: var(--dim); line-height: 1.55; }
.sect { font-family: var(--mono); font-size: 10.5px; letter-spacing: .18em; color: var(--sky); text-transform: uppercase;
        margin: 8px 0 10px; display: flex; align-items: center; gap: 10px; }
.sect::after { content: ""; flex: 1; height: 1px; background: linear-gradient(90deg, rgba(56,189,248,0.3), transparent); }

[data-testid="stDataFrame"] { border: 1px solid rgba(56,189,248,0.16); border-radius: 12px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════
# 4. HELPER UMUM
# ════════════════════════════════════════════════════════════════════════
def H(s: str) -> str:
    """Rapatkan HTML: hapus indentasi & baris kosong agar parser Markdown tidak memecah blok."""
    return "\n".join(line.strip() for line in s.splitlines() if line.strip())


def dec(x, d=1) -> str:
    """Angka desimal gaya Indonesia (koma)."""
    return f"{x:.{d}f}".replace(".", ",")


def fmt_int(n) -> str:
    return f"{int(n):,}".replace(",", ".")


def fmt_pct(x, d=1) -> str:
    return dec(x, d) + "%"


def rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def lat_str(v, d=2) -> str:
    return f"{dec(abs(v), d)}°{'LS' if v < 0 else 'LU'}"


def lon_str(v, d=2) -> str:
    return f"{dec(v, d)}°BT"


def panel(title: str, body: str, kicker: str = "", meta: str = "", cls: str = "") -> str:
    return H(
        f"<div class='glass {cls}'>"
        f"<div class='panel-head'><div><div class='panel-kicker'>{kicker}</div>"
        f"<div class='panel-title'>{title}</div></div><div class='panel-meta'>{meta}</div></div>"
        f"{body}</div>"
    )


def stat_rows(rows) -> str:
    return "".join(f"<div class='srow'><div class='sk'>{k}</div><div class='sv'>{v}</div></div>" for k, v in rows)


def tiles(items) -> str:
    out = []
    for k, v, s in items:
        sub = f"<div class='s'>{s}</div>" if s else ""
        out.append(f"<div class='tile'><div class='k'>{k}</div><div class='v'>{v}</div>{sub}</div>")
    return f"<div class='tiles'>{''.join(out)}</div>"


def fig_to_img(fig: Figure, alt: str = "figure") -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=FIG_DPI, bbox_inches="tight", pad_inches=0.12,
                facecolor=fig.get_facecolor())
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"<div class='figframe'><img alt='{escape(alt)}' src='data:image/png;base64,{b64}'/></div>"


def alert_status(count3: int, pct3: float):
    if count3 == 0:
        return NORMAL_STATUS
    for lower, name, color in ALERT_LEVELS:
        if pct3 >= lower:
            return name, color
    return "Waspada", "#F59E0B"


def status_pill(name: str, color: str) -> str:
    glow = f"box-shadow:0 0 16px -2px {rgba(color, 0.7)};" if name == "Siaga Tinggi" else ""
    return (f"<span class='pill' style='color:{color};border-color:{rgba(color, 0.55)};"
            f"background:{rgba(color, 0.12)};{glow}'>{escape(name)}</span>")


def best_arch() -> str | None:
    return fc3.get_best_arch(str(MODEL_DIR))


def arch_label(arch_key: str) -> str:
    name = ARCH_DISPLAY[arch_key]
    return f"{name} (Terbaik)" if arch_key == best_arch() else name


def ckpt_exists(arch_key: str) -> bool:
    return (MODEL_DIR / f"best_{arch_key}.pth").exists()


def wilson_ci(p: float, n: int, z: float = 1.96):
    """Interval kepercayaan Wilson untuk proporsi p (0–1) dengan n sampel."""
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


# ════════════════════════════════════════════════════════════════════════
# 5. MODEL — DI-CACHE SEKALI PER ARSITEKTUR
# ════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False, max_entries=3)
def load_bundle(arch: str, model_dir: str):
    """Muat model + engine Grad-CAM sekali per arsitektur; pindah arsitektur berikutnya instan."""
    model, arch = fc3.load_model(model_dir=model_dir, arch=arch)
    cam = fc3.build_cam_engine(model, arch)
    return model, cam


# ════════════════════════════════════════════════════════════════════════
# 6. HELPER FIGURE (Matplotlib OO API — tanpa pyplot)
# ════════════════════════════════════════════════════════════════════════
def _edges(coords, n_pix):
    """Batas tepi (min, max) untuk n_pix piksel dari koordinat pusat piksel `coords`."""
    res = (coords[-1] - coords[0]) / max(len(coords) - 1, 1)
    a = coords[0] - res / 2
    b = coords[0] + (n_pix - 0.5) * res
    return float(min(a, b)), float(max(a, b))


def _mono_ticks(ax, size=8.5):
    ax.tick_params(which="both", colors=TXT_DIM, labelsize=size, length=3, width=0.6)
    try:
        ax.tick_params(labelfontfamily=MONO)   # Matplotlib ≥ 3.8
    except (TypeError, ValueError, AttributeError):
        for lab in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
            lab.set_fontfamily(MONO)


def _style_axes(ax, grid=True):
    ax.set_facecolor(AX_BG)
    for s in ax.spines.values():
        s.set_color(SPINE)
        s.set_linewidth(0.8)
    if grid:
        ax.grid(True, which="major", color=GRID, lw=0.6, ls=(0, (3, 3)))
    _mono_ticks(ax)


def _geo_axes(ax, lon_step=1.0, lat_step=0.5, d=1):
    _style_axes(ax, grid=False)
    ax.xaxis.set_major_locator(MultipleLocator(lon_step))
    ax.yaxis.set_major_locator(MultipleLocator(lat_step))
    ax.xaxis.set_minor_locator(MultipleLocator(lon_step / 2))
    ax.yaxis.set_minor_locator(MultipleLocator(lat_step / 2))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: lon_str(v, d)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: lat_str(v, d)))
    ax.grid(True, which="major", color=GRID, lw=0.6, ls=(0, (3, 3)))
    ax.grid(True, which="minor", color=GRID_MINOR, lw=0.4, ls=(0, (1, 3)))
    _mono_ticks(ax)


def _stroke(artist, width=3.0):
    eff = [pe.withStroke(linewidth=width, foreground="#020617")]
    try:
        artist.set_path_effects(eff)            # Matplotlib ≥ 3.8 (ContourSet = Collection)
    except AttributeError:
        for c in getattr(artist, "collections", []):
            c.set_path_effects(eff)


def _iso_contour(ax, x, y, z, lw=1.4, ls="solid", alpha=1.0) -> bool:
    finite = z[np.isfinite(z)]
    if not (finite.size and finite.min() < ISO_K < finite.max()):
        return False
    cs = ax.contour(x, y, np.ma.masked_invalid(z), levels=[ISO_K], colors=ISO_C,
                    linewidths=lw, linestyles=ls, alpha=alpha, zorder=6)
    _stroke(cs, width=lw + 2.0)
    return True


def _tag(ax, x, y, text, ha="left", va="top", size=9.0, color=TXT):
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=size, family=MONO, color=color,
            zorder=12, linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.5,rounding_size=0.25", facecolor=(0.016, 0.031, 0.071, 0.84),
                      edgecolor=(0.22, 0.74, 0.97, 0.38), lw=0.8))


def _titles(ax, left, right=""):
    ax.set_title(left, loc="left", color=TXT_HI, fontsize=12.5, fontweight=600, pad=10)
    if right:
        ax.set_title(right, loc="right", color=TXT_DIM, fontsize=9, family=MONO, pad=10)


def _hatch_bg(ax, x0, x1, y0, y1):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=NODATA_BG, edgecolor=NODATA_HATCH,
                           hatch="////", lw=0, zorder=0))


def _cbar(fig, im, cax, label, orientation="vertical", extend="neither"):
    cb = fig.colorbar(im, cax=cax, orientation=orientation, extend=extend)
    cb.outline.set_edgecolor(SPINE)
    cb.outline.set_linewidth(0.8)
    _mono_ticks(cax, 8)
    cb.set_label(label, color=TXT_DIM, fontsize=9.5)
    return cb


# ════════════════════════════════════════════════════════════════════════
# 7. FIGURE ILMIAH
# ════════════════════════════════════════════════════════════════════════
def make_map_figure(result) -> Figure:
    """A: peta prediksi 4 kelas (patch_map); B: BT IR1 (bt_jb) + isoterm 235 K."""
    patch_map, proba_map, bt = result["patch_map"], result["proba_map"], result["bt_jb"]
    lat, lon = result["lat_jb"], result["lon_jb"]
    stats = result["stats"]
    h, w = bt.shape
    n_rows, n_cols = patch_map.shape

    origin = "upper" if lat[0] > lat[-1] else "lower"   # baris 0 = utara bila lintang menurun
    lon_lo, lon_hi = _edges(lon, w)
    lat_lo, lat_hi = _edges(lat, h)
    px0, px1 = _edges(lon, n_cols * PS)
    py0, py1 = _edges(lat, n_rows * PS)
    cw, ch = (px1 - px0) / max(n_cols, 1), (py1 - py0) / max(n_rows, 1)

    # Tinggi figure mengikuti rasio aspek domain agar tidak ada ruang kosong.
    aspect = (lat_hi - lat_lo) / max(lon_hi - lon_lo, 1e-9)
    ax_h = 5.0 * aspect
    fig_h = max(3.8, ax_h + 1.6)
    fig = Figure(figsize=(12.5, fig_h), facecolor=FIG_BG)
    gs = fig.add_gridspec(1, 2, left=0.07, right=0.915, top=1 - 0.5 / fig_h, bottom=1.05 / fig_h, wspace=0.2)
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    for ax in (ax1, ax2):
        _geo_axes(ax)
        _hatch_bg(ax, lon_lo, lon_hi, lat_lo, lat_hi)

    # ── A. Prediksi kelas CNN ──────────────────────────
    cmap = ListedColormap([CLASS_COLORS[k] for k in range(4)])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    ax1.imshow(np.ma.masked_less(patch_map, 0), cmap=cmap, norm=norm, origin=origin,
               extent=[px0, px1, py0, py1], interpolation="nearest", zorder=1, alpha=0.94)
    if n_cols > 1:
        ax1.vlines([px0 + k * cw for k in range(1, n_cols)], py0, py1, colors=AX_BG, lw=1.4, zorder=2)
    if n_rows > 1:
        ax1.hlines([py0 + k * ch for k in range(1, n_rows)], px0, px1, colors=AX_BG, lw=1.4, zorder=2)
    ax1.add_patch(Rectangle((px0, py0), px1 - px0, py1 - py0, fill=False,
                            edgecolor=(0.22, 0.74, 0.97, 0.35), lw=0.8, zorder=3))
    if n_rows * n_cols <= 72:   # anotasi confidence per sel bila grid tidak terlalu padat
        for ri in range(n_rows):
            for ci in range(n_cols):
                if patch_map[ri, ci] < 0:
                    continue
                x = px0 + (ci + 0.5) * cw
                # bagian bawah sel (visual), sehingga kotak statistik di pojok tidak menutupinya
                y = (py1 - (ri + 0.8) * ch) if origin == "upper" else (py0 + (ri + 0.2) * ch)
                ax1.text(x, y, dec(float(proba_map[ri, ci].max()), 2), ha="center", va="center",
                         fontsize=8.5, family=MONO, fontweight="bold", color="#020617", zorder=4)
    _iso_contour(ax1, lon, lat, bt, lw=1.1, ls="dashed", alpha=0.9)
    pct23 = stats["pct_2"] + stats["pct_3"]
    _tag(ax1, 0.015, 0.975,
         f"DEEP {dec(stats['pct_3'])}% (n={stats['count_3']})\n"
         f"KONV {dec(pct23)}% · VALID {stats['total_patches']}")
    _titles(ax1, "A   Prediksi Kelas CNN", stats["datetime"])

    # ── B. Brightness Temperature IR1 ──────────────────
    bt_cmap = mpl.colormaps[BT_CMAP].with_extremes(bad=(0, 0, 0, 0))
    im = ax2.imshow(bt, cmap=bt_cmap, vmin=BT_VMIN, vmax=BT_VMAX, origin=origin,
                    extent=[lon_lo, lon_hi, lat_lo, lat_hi], interpolation="nearest", zorder=1)
    has_iso = _iso_contour(ax2, lon, lat, bt, lw=1.5)
    finite = bt[np.isfinite(bt)]
    frac = float((finite < ISO_K).mean() * 100) if finite.size else 0.0
    _tag(ax2, 0.015, 0.975,
         f"BT min  {dec(float(finite.min()))} K\n"
         f"BT maks {dec(float(finite.max()))} K\n"
         f"BT<235K {dec(frac)}% piksel" if finite.size else "Tidak ada piksel valid")
    if not has_iso:
        _tag(ax2, 0.985, 0.03, "tidak ada piksel BT < 235 K", ha="right", va="bottom", size=8.5, color=TXT_DIM)
    cax = ax2.inset_axes([1.03, 0.0, 0.026, 1.0])
    cb = _cbar(fig, im, cax, "Brightness Temperature IR1 (K)", extend="both")
    cb.ax.axhline(ISO_K, color=ISO_C, lw=1.3)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    _titles(ax2, "B   Brightness Temperature IR1", "Band 13 · 10,4 μm")

    for ax in (ax1, ax2):
        ax.set_xlim(lon_lo, lon_hi)
        ax.set_ylim(lat_lo, lat_hi)

    handles = [Patch(facecolor=CLASS_COLORS[k], edgecolor="none", label=LABEL_NAMES[k]) for k in range(4)]
    handles.append(Patch(facecolor=NODATA_BG, edgecolor=NODATA_HATCH, hatch="////", label="Tanpa data / dibuang"))
    iso = Line2D([], [], color=ISO_C, lw=1.5, label="Isoterm 235 K")
    iso.set_path_effects([pe.withStroke(linewidth=3.5, foreground="#020617")])
    handles.append(iso)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=6, frameon=False,
               fontsize=9.5, labelcolor=TXT, handlelength=1.5, handleheight=1.0, columnspacing=1.6)
    return fig


def _gradcam_patch(result):
    """Cari patch yang dipakai Grad-CAM (berdasarkan patch_idx, cadangan: koordinat)."""
    gc, patches = result["gradcam"], result["patches"]
    idx = gc.get("patch_idx")
    if isinstance(idx, (int, np.integer)) and 0 <= idx < len(patches):
        p = patches[idx]
        if p["lat_c"] == gc["lat_c"] and p["lon_c"] == gc["lon_c"]:
            return p
    for p in patches:
        if p["lat_c"] == gc["lat_c"] and p["lon_c"] == gc["lon_c"]:
            return p
    return None


def _cam_to_patch(cam, n=PS):
    """Turunkan peta Grad-CAM (mis. 224×224) ke resolusi patch n×n."""
    hh, ww = cam.shape
    if hh % n == 0 and ww % n == 0:
        return cam.reshape(n, hh // n, n, ww // n).mean(axis=(1, 3))
    iy = ((np.arange(n) + 0.5) * hh / n).astype(int)
    ix = ((np.arange(n) + 0.5) * ww / n).astype(int)
    return cam[np.ix_(iy, ix)]


def gradcam_geometry(result):
    """Geometri & statistik saliency patch Grad-CAM. None bila patch tidak ditemukan."""
    p = _gradcam_patch(result)
    if p is None:
        return None
    r, c = p["row"], p["col"]
    lat_p = np.asarray(result["lat_jb"][r:r + PS], dtype=float)
    lon_p = np.asarray(result["lon_jb"][c:c + PS], dtype=float)
    raw = np.asarray(p["patch_raw"], dtype=float)
    cam = np.asarray(result["gradcam"]["gradcam_map"], dtype=float)
    origin = "upper" if lat_p[0] > lat_p[-1] else "lower"
    x0, x1 = _edges(lon_p, PS)
    y0, y1 = _edges(lat_p, PS)

    iy, ix = np.unravel_index(int(np.argmax(cam)), cam.shape)
    peak_lon = x0 + (ix + 0.5) / cam.shape[1] * (x1 - x0)
    fy = (iy + 0.5) / cam.shape[0]
    peak_lat = (y1 - fy * (y1 - y0)) if origin == "upper" else (y0 + fy * (y1 - y0))

    cam32 = _cam_to_patch(cam)
    hi = cam32 >= 0.5
    return {
        "patch": p, "raw": raw, "cam": cam, "lat_p": lat_p, "lon_p": lon_p, "origin": origin,
        "extent": [x0, x1, y0, y1], "peak": (peak_lat, peak_lon),
        "hi_frac": float(hi.mean() * 100),
        "bt_hi": float(raw[hi].mean()) if hi.any() else None,
        "bt_lo": float(raw[~hi].mean()) if (~hi).any() else None,
        "bt_min": float(raw.min()),
    }


def make_gradcam_figure(result, geo) -> Figure:
    """A: BT patch (K); B: Grad-CAM saliency; C: overlay spasial (BT abu-abu + saliency)."""
    gc = result["gradcam"]
    raw, cam, ext, origin = geo["raw"], geo["cam"], geo["extent"], geo["origin"]
    lat_p, lon_p = geo["lat_p"], geo["lon_p"]
    plat, plon = geo["peak"]

    fig = Figure(figsize=(12.5, 4.9), facecolor=FIG_BG)
    gs = fig.add_gridspec(1, 3, left=0.06, right=0.985, top=0.9, bottom=0.2, wspace=0.34)
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax in axs:
        _style_axes(ax)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: lon_str(v, 2)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: lat_str(v, 2)))

    # A — termal
    im_a = axs[0].imshow(raw, cmap=BT_CMAP, vmin=BT_VMIN, vmax=BT_VMAX, origin=origin,
                         extent=ext, interpolation="nearest")
    _iso_contour(axs[0], lon_p, lat_p, raw, lw=1.3)
    _titles(axs[0], "A   Citra Termal IR1", f"med {dec(gc['bt_median'])} K")

    # B — saliency
    im_b = axs[1].imshow(cam, cmap=CAM_CMAP, vmin=0, vmax=1, origin=origin, extent=ext, interpolation="bilinear")
    cs = axs[1].contour(cam, levels=[0.5], colors="white", linewidths=1.0, linestyles="dashed",
                        extent=ext, origin=origin)
    _stroke(cs, 2.6)
    mk = axs[1].plot(plon, plat, marker="+", ms=15, mew=2.2, color="white", zorder=8)[0]
    mk.set_path_effects([pe.withStroke(linewidth=4.5, foreground="#020617")])
    _titles(axs[1], "B   Grad-CAM Saliency", "kelas 3")

    # C — overlay spasial
    axs[2].imshow(raw, cmap="gray_r", vmin=BT_VMIN, vmax=BT_VMAX, origin=origin, extent=ext, interpolation="nearest")
    rgba_cam = mpl.colormaps[CAM_CMAP](cam)
    rgba_cam[..., 3] = np.clip((cam - 0.2) / 0.8, 0, 1) * 0.8
    axs[2].imshow(rgba_cam, origin=origin, extent=ext, interpolation="bilinear")
    cs2 = axs[2].contour(cam, levels=[0.5], colors="white", linewidths=1.0, extent=ext, origin=origin)
    _stroke(cs2, 2.6)
    _iso_contour(axs[2], lon_p, lat_p, raw, lw=1.1, ls="dashed")
    _titles(axs[2], "C   Spatial Overlay", f"conf {dec(gc['confidence'], 3)}")

    for ax, im, lab in ((axs[0], im_a, "Brightness Temperature (K)"),
                        (axs[1], im_b, "Relevansi Grad-CAM (ternormalisasi 0–1)"),
                        (axs[2], im_b, "Saliency di atas BT (abu-abu: dingin = terang)")):
        cax = ax.inset_axes([0.0, -0.17, 1.0, 0.04])
        cb = _cbar(fig, im, cax, lab, orientation="horizontal")
        if im is im_a:
            cb.ax.axvline(ISO_K, color=ISO_C, lw=1.3)
            cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
        else:
            cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: dec(v, 1)))
    return fig


def make_scatter_figure(result, thr_pct: int) -> Figure:
    """BT median patch vs confidence, diwarnai kelas prediksi."""
    fig = Figure(figsize=(7.8, 4.0), facecolor=FIG_BG)
    ax = fig.add_subplot(111)
    _style_axes(ax)
    patches = result["patches"]
    for k in range(4):
        pts = [(p["bt_median"], p["confidence"]) for p in patches if p["pred"] == k]
        if not pts:
            continue
        x, y = zip(*pts)
        ax.scatter(x, y, s=46, color=CLASS_COLORS[k], edgecolors=FIG_BG, linewidths=0.8,
                   label=SHORT_NAMES[k], zorder=4, alpha=0.95)
    vl = ax.axvline(ISO_K, color=ISO_C, lw=1.2, ls=(0, (4, 2)), zorder=3)
    vl.set_path_effects([pe.withStroke(linewidth=3, foreground="#020617")])
    ax.axhline(thr_pct / 100, color="#38BDF8", lw=0.9, ls=(0, (2, 2)), alpha=0.8, zorder=2)
    ax.text(ISO_K, 1.035, " 235 K", color=ISO_C, fontsize=7.5, family=MONO, va="bottom")
    ax.text(1.0, thr_pct / 100, f"threshold Grad-CAM {thr_pct}% ",
            transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7.5, family=MONO, color="#38BDF8")
    ax.set_ylim(0.0, 1.06)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: dec(v, 1)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.set_xlabel("BT median patch (K)", fontsize=9)
    ax.set_ylabel("Confidence prediksi", fontsize=9)
    leg = ax.legend(loc="lower left", fontsize=8, frameon=True, ncol=2, labelcolor=TXT)
    leg.get_frame().set_facecolor((0.016, 0.031, 0.071, 0.85))
    leg.get_frame().set_edgecolor(SPINE)
    fig.tight_layout()
    return fig


def make_efficiency_figure() -> Figure:
    """Akurasi vs jumlah parameter (skala log)."""
    best = best_arch() or "resnet50"
    fig = Figure(figsize=(7.2, 4.0), facecolor=FIG_BG)
    ax = fig.add_subplot(111)
    _style_axes(ax)
    ax.set_xscale("log")
    accs = []
    for key, name in ARCH_DISPLAY.items():
        sp = MODEL_SPECS[key]
        if sp["accuracy"] is None:
            continue
        x, y = sp["params_m"], sp["accuracy"]
        accs.append(y)
        is_best = key == best
        col = CLASS_COLORS[3] if is_best else CLASS_COLORS[1]
        if TEST_N:
            lo, hi = wilson_ci(y / 100, TEST_N)
            ax.errorbar(x, y, yerr=[[y - lo * 100], [hi * 100 - y]], fmt="none", ecolor=col,
                        elinewidth=1.2, capsize=4, alpha=0.8, zorder=3)
        if is_best:
            ax.scatter([x], [y], s=520, color=col, alpha=0.16, zorder=3, linewidths=0)
        ax.scatter([x], [y], s=110, color=col, edgecolors=FIG_BG, linewidths=1.2, zorder=4)
        f1 = f" · F1 {dec(sp['f1'], 2)}%" if sp["f1"] is not None else ""
        ax.annotate(f"{name}\nacc {dec(y, 2)}%{f1}", (x, y), xytext=(10, -4), textcoords="offset points",
                    fontsize=8, family=MONO, color=TXT_HI if is_best else TXT, va="top", zorder=5)
    if accs:
        ax.set_ylim(min(accs) - 6, min(100, max(accs) + 4))
    ax.set_xlim(1.2, 400)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}M"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(True, which="minor", axis="x", color=GRID_MINOR, lw=0.4)
    ax.set_xlabel("Jumlah parameter (juta, skala log)", fontsize=9)
    ax.set_ylabel("Akurasi test", fontsize=9)
    _mono_ticks(ax)
    fig.tight_layout()
    return fig


# ════════════════════════════════════════════════════════════════════════
# 8. HTML BUILDERS
# ════════════════════════════════════════════════════════════════════════
def build_banner(nav, result, meta, arch_key) -> str:
    title, sub = PAGE_COPY[nav]
    if result and meta:
        arch = meta["arch"]
        model_state, pcol = "MODEL AKTIF", "#10B981"
        status, scol = alert_status(result["stats"]["count_3"], result["stats"]["pct_3"])
        dt_obj = result.get("dt_obj")
        obs = escape(result["stats"]["datetime"])
        clock_v = dt_obj.strftime("%H:%M") + " UTC" if dt_obj else "—"
        clock_s = (dt_obj + timedelta(hours=7)).strftime("%Y-%m-%d · %H:%M WIB") if dt_obj else "timestamp tak terbaca"
    else:
        arch = arch_key
        ok = ckpt_exists(arch)
        model_state, pcol = ("MODEL SIAP", "#38BDF8") if ok else ("CHECKPOINT HILANG", "#F59E0B")
        status, scol = "Standby", "#64748B"
        obs, clock_v, clock_s = "—", "—:— UTC", "menunggu deteksi"
    domain = (f"{dec(abs(fc3.LAT_MIN), 2)}–{dec(abs(fc3.LAT_MAX), 2)}°LS · "
              f"{dec(fc3.LON_MIN, 2)}–{dec(fc3.LON_MAX, 2)}°BT")
    glow = " style='box-shadow:0 0 22px -6px rgba(244,63,94,0.7);'" if status == "Siaga Tinggi" else ""
    cls = "glass alert-high" if status == "Siaga Tinggi" else "glass"
    return H(f"""
    <div class='{cls}' style='padding:22px 24px 16px;'>
      <div class='tb-top'>
        <div>
          <div class='tb-brand'>Geostationary Meteorological Intelligence · Command Center</div>
          <div class='tb-title'>{title}</div>
          <div class='tb-sub'>{sub}</div>
        </div>
        <div class='tb-clock'>
          <div class='k'>Waktu observasi</div>
          <div class='v'>{clock_v}</div>
          <div class='s'>{clock_s}</div>
        </div>
      </div>
      <div class='tb-strip'>
        <span class='chip' style='color:{pcol};'><span class='pulse' style='background:{pcol};box-shadow:0 0 8px {pcol};'></span>{model_state} · {escape(ARCH_DISPLAY.get(arch, arch)).upper()}</span>
        <span class='chip'><span class='k'>OBS</span>{obs}</span>
        <span class='chip'>{SENSOR_TAG}</span>
        <span class='chip'><span class='k'>DOMAIN</span>{domain}</span>
        <span class='chip'{glow}><span class='k'>STATUS KONVEKTIF</span>{status_pill(status, scol)}</span>
      </div>
    </div>""")


def build_metric_cards(result) -> str:
    s = result["stats"]
    n_cells = max(result["n_rows"] * result["n_cols"], 1)
    coverage = s["total_patches"] / n_cells * 100
    counts = {k: s[f"count_{k}"] for k in range(4)}
    top = max(counts.values())
    doms = [k for k, v in counts.items() if v == top]
    dom = doms[0]
    dom_name = " / ".join(SHORT_NAMES[k] for k in doms)
    status, scol = alert_status(s["count_3"], s["pct_3"])
    high = status == "Siaga Tinggi"
    pct23 = s["pct_2"] + s["pct_3"]
    dt_obj = result.get("dt_obj")
    season = {"hujan": "Musim hujan", "kemarau": "Musim kemarau"}.get(s["season"], "Musim tak diketahui")
    if dt_obj:
        wib = dt_obj + timedelta(hours=7)
        time_val = f"{dt_obj:%H:%M}<small>UTC</small>"
        time_sub = (f"<span class='mono'>{dt_obj:%Y-%m-%d}</span><span class='mono'>{wib:%H:%M} WIB</span>"
                    f"<span>{season}</span>")
    else:
        time_val = "—"
        time_sub = "<span>Timestamp tidak terbaca dari nama file</span>"
    c3 = CLASS_COLORS[3]
    return H(f"""
    <div class='kpi-grid'>
      <div class='glass kpi' style='--accent:#38BDF8;'>
        <div class='kpi-label'><span>Total Patch Valid</span><i>01</i></div>
        <div class='kpi-val'>{fmt_int(s['total_patches'])}<small>/ {fmt_int(n_cells)} sel</small></div>
        <div class='meter'><i style='width:{coverage:.1f}%;background:#38BDF8;'></i></div>
        <div class='kpi-sub'><span>Patch <span class='mono'>{PS}×{PS} px</span></span>
          <span>Grid <span class='mono'>{result['n_rows']}×{result['n_cols']}</span></span>
          <span>Cakupan <span class='mono'>{fmt_pct(coverage)}</span></span></div>
      </div>
      <div class='glass kpi {"alert-high" if high else ""}' style='--accent:{c3};'>
        <div class='kpi-label'><span>Patch Deep Convection</span><i>02</i></div>
        <div class='kpi-val' style='color:{c3};text-shadow:0 0 22px {rgba(c3, 0.45)};'>{fmt_int(s['count_3'])}<small>{fmt_pct(s['pct_3'])}</small></div>
        <div class='meter'><i style='width:{s["pct_3"]:.1f}%;background:{c3};box-shadow:0 0 10px {c3};'></i></div>
        <div class='kpi-sub'><span>Moderate <span class='mono'>{fmt_int(s['count_2'])} ({fmt_pct(s['pct_2'])})</span></span>
          <span>Konvektif total <span class='mono'>{fmt_pct(pct23)}</span></span></div>
      </div>
      <div class='glass kpi' style='--accent:#F59E0B;'>
        <div class='kpi-label'><span>Waktu Observasi</span><i>03</i></div>
        <div class='kpi-val'>{time_val}</div>
        <div class='meter' style='visibility:hidden;'><i></i></div>
        <div class='kpi-sub'>{time_sub}</div>
      </div>
      <div class='glass kpi {"alert-high" if high else ""}' style='--accent:{scol};'>
        <div class='kpi-label'><span>Kelas Dominan · Status Siaga</span><i>04</i></div>
        <div class='kpi-val word' style='color:{CLASS_COLORS[dom]};'>{dom_name}</div>
        <div class='kpi-sub' style='align-items:center;'>{status_pill(status, scol)}
          <span><span class='mono'>{fmt_pct(s[f'pct_{dom}'])}</span> patch</span></div>
      </div>
    </div>""")


def build_map_panel(result) -> str:
    body = (fig_to_img(make_map_figure(result), "Peta prediksi dan citra IR1")
            + "<div class='note'>Sel arsir = patch dibuang (mengandung NaN / BT di luar 150–340 K) atau sisa tepi "
              "citra yang tidak membentuk patch utuh. Angka pada sel = confidence kelas terprediksi. "
              "Garis putih = isoterm 235 K (ambang klasik puncak awan konvektif dalam) sebagai acuan fisis, "
              "bukan label kebenaran.</div>")
    return panel("Peta Distribusi Spasial — Prediksi CNN vs Citra IR1", body,
                 kicker="Spatial · Panel A/B",
                 meta=f"grid {result['n_rows']}×{result['n_cols']} · {PS}×{PS} px · dpi {FIG_DPI}")


def build_gradcam_panel(result, thr_pct: int) -> str:
    gc = result["gradcam"]
    title = "Grad-CAM — Interpretasi Fitur Patch Deep Convection"
    kicker = "Explainable AI · Panel A/B/C"
    meta = f"threshold ≥ {thr_pct}%"
    if "gradcam_map" not in gc:
        info = escape(gc.get("info", "Grad-CAM tidak tersedia."))
        body = (f"<div class='step'><div class='no'>INFO</div><div class='d'>{info}<br>"
                f"Turunkan threshold confidence di sidebar lalu jalankan ulang deteksi bila perlu.</div></div>")
        return panel(title, body, kicker=kicker, meta=meta)
    geo = gradcam_geometry(result)
    if geo is None:
        body = "<div class='step'><div class='d'>Patch Grad-CAM tidak ditemukan pada daftar patch.</div></div>"
        return panel(title, body, kicker=kicker, meta=meta)

    plat, plon = geo["peak"]
    contrast = ""
    if geo["bt_hi"] is not None and geo["bt_lo"] is not None:
        contrast = f"{dec(geo['bt_hi'])} / {dec(geo['bt_lo'])} K"
    elif geo["bt_hi"] is not None:
        contrast = f"{dec(geo['bt_hi'])} K / —"
    meta_tiles = tiles([
        ("Pusat patch", f"{lat_str(gc['lat_c'], 3)}<br>{lon_str(gc['lon_c'], 3)}", None),
        ("BT median · min", f"{dec(gc['bt_median'], 2)} K", f"min patch {dec(geo['bt_min'], 2)} K"),
        ("Confidence Deep Conv", fmt_pct(gc["confidence"] * 100, 2),
         f"{gc.get('n_candidates', 1)} kandidat ≥ threshold; dipilih tertinggi"),
        ("Puncak saliency", f"{lat_str(plat, 3)}<br>{lon_str(plon, 3)}", "ditandai + pada panel B"),
        ("Area saliency ≥ 0,5", fmt_pct(geo["hi_frac"]), "fraksi luas patch"),
        ("BT rata² saliency tinggi / rendah", contrast or "—",
         "sanity check fisis: wilayah relevan seharusnya lebih dingin"),
    ])
    legend = ("<div class='legend'>"
              "<span><b>A</b> BT patch asli (Kelvin) dengan isoterm 235 K.</span>"
              "<span><b>B</b> Saliency Grad-CAM kelas Deep Convection; garis putus = kontur 0,5.</span>"
              "<span><b>C</b> Saliency ≥ 0,2 ditumpuk di atas BT abu-abu (dingin = terang).</span>"
              "</div><div class='note'>Saliency menunjukkan area yang paling mendorong skor kelas, bukan bukti "
              "kausal fisis. Resolusi efektifnya dibatasi feature map layer target (ResNet-50/MobileNetV2: 7×7, "
              "≈4,6 px patch per sel), sehingga peta tampak halus karena interpolasi.</div>")
    body = fig_to_img(make_gradcam_figure(result, geo), "Grad-CAM tiga panel") + meta_tiles + legend
    return panel(title, body, kicker=kicker, meta=meta)


def build_distribution_panel(stats) -> str:
    seg = "".join(
        f"<i style='width:{stats[f'pct_{k}']:.2f}%;background:{CLASS_COLORS[k]};'></i>"
        for k in range(4) if stats[f"pct_{k}"] > 0
    )
    rows = []
    for k in range(4):
        pct, cnt = stats[f"pct_{k}"], stats[f"count_{k}"]
        col = CLASS_COLORS[k]
        glow = f"box-shadow:0 0 10px {col};" if k == 3 else ""
        rows.append(
            f"<div class='drow'><div class='drow-top'>"
            f"<span class='drow-name'><span class='sw' style='background:{col};{glow}'></span>{LABEL_NAMES[k]}</span>"
            f"<span class='drow-val'>{fmt_int(cnt)} <span>·</span> {fmt_pct(pct)}</span></div>"
            f"<div class='track'><i style='width:{pct:.1f}%;background:{col};{glow}'></i></div></div>"
        )
    return panel("Komposisi 4 Kelas Awan", f"<div class='stack'>{seg}</div>{''.join(rows)}",
                 kicker="Distribution", meta=f"n = {fmt_int(stats['total_patches'])}")


def build_info_panel(result, meta) -> str:
    stats, bt = result["stats"], result["bt_jb"]
    season = {"hujan": "Musim Hujan", "kemarau": "Musim Kemarau"}.get(stats["season"], "—")
    rows = stat_rows([
        ("Berkas", escape(result["filename"])),
        ("Musim (dari timestamp)", season),
        ("Rata-rata confidence", fmt_pct(stats["mean_confidence"] * 100)),
        ("BT min / maks citra", f"{dec(float(np.nanmin(bt)))} / {dec(float(np.nanmax(bt)))} K"),
        ("Model", ARCH_DISPLAY.get(meta["arch"], meta["arch"])),
        ("Device", str(fc3.device).upper()),
        ("Waktu inferensi", f"{dec(result['elapsed_sec'], 2)} detik"),
    ])
    return panel("Ringkasan Citra & Inferensi", rows, kicker="Telemetry")


def _cellbar(v, best_row=False, is_top=False):
    if v is None:
        return "<span class='dim'>—</span>"
    fill = "linear-gradient(90deg,#F43F5E,#F59E0B)" if best_row else "linear-gradient(90deg,#38BDF8,#10B981)"
    mark = "<span class='top'>▲</span>" if is_top else ""
    return (f"<div class='cellbar'><div class='track'><i style='width:{min(v, 100):.2f}%;background:{fill};'></i></div>"
            f"<span class='v'>{fmt_pct(v, 2)}{mark}</span></div>")


def build_comparison_table() -> str:
    best = best_arch() or "resnet50"
    tops = {}
    for m in ("accuracy", "precision", "recall", "f1"):
        vals = [sp[m] for sp in MODEL_SPECS.values() if sp[m] is not None]
        tops[m] = max(vals) if vals else None
    ci_head = "<th>IK 95% akurasi</th>" if TEST_N else ""
    rows = []
    for key, name in ARCH_DISPLAY.items():
        sp = MODEL_SPECS[key]
        is_best = key == best
        is_top = {m: sp[m] is not None and sp[m] == tops[m] for m in tops}
        plain = lambda m: ("<span class='dim'>—</span>" if sp[m] is None  # noqa: E731
                           else fmt_pct(sp[m], 2) + ("<span class='top'>▲</span>" if is_top[m] else ""))
        badge = "<span class='badge'>Terpilih</span>" if is_best else ""
        ckpt = "<span class='ok'>✓ tersedia</span>" if ckpt_exists(key) else "<span class='dim'>✗ belum ada</span>"
        ci_cell = ""
        if TEST_N:
            if sp["accuracy"] is None:
                ci_cell = "<td class='n'><span class='dim'>—</span></td>"
            else:
                lo, hi = wilson_ci(sp["accuracy"] / 100, TEST_N)
                ci_cell = f"<td class='n'>{dec(lo * 100)}–{dec(hi * 100)}%</td>"
        rows.append(
            f"<tr class='{'best' if is_best else ''}'>"
            f"<td><b style='font-weight:600;'>{name}</b>{badge}</td>"
            f"<td>{_cellbar(sp['accuracy'], is_best, is_top['accuracy'])}</td>"
            f"<td class='n'>{plain('precision')}</td>"
            f"<td class='n'>{plain('recall')}</td>"
            f"<td>{_cellbar(sp['f1'], is_best, is_top['f1'])}</td>"
            f"<td class='n'>{dec(sp['params_m'], 1)}M</td>{ci_cell}"
            f"<td class='n'>{ckpt}</td></tr>"
        )
    n_note = (f"IK 95% = interval Wilson dengan n = {TEST_N} sampel test."
              if TEST_N else
              "Isi <code>TEST_N</code> di <code>app.py</code> untuk menampilkan interval kepercayaan 95%; "
              "selisih beberapa poin persen pada test set kecil belum tentu bermakna (uji McNemar dianjurkan).")
    table = (
        "<div class='tscroll'><table class='dtable'><thead><tr><th>Arsitektur</th><th>Akurasi</th><th>Precision</th>"
        f"<th>Recall</th><th>F1-Score</th><th>Parameter</th>{ci_head}<th>Checkpoint</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
        "<div class='note'>▲ = nilai tertinggi per metrik (seri ditandai semua). Bilah berskala 0–100%. "
        "Parameter dihitung untuk head 4 kelas. Model terpilih dibaca dari <code>models/best_arch.txt</code>. "
        f"{n_note}</div>"
    )
    return panel("Evaluasi Komparatif Arsitektur Transfer Learning CNN", table,
                 kicker="Model Benchmark", meta="test set · metrik dari notebook training")


def build_efficiency_panel() -> str:
    return panel("Akurasi vs Skala Komputasi", fig_to_img(make_efficiency_figure(), "Akurasi vs parameter")
                 + "<div class='note'>Sumbu-x logaritmik. Titik merah = model terpilih. "
                   "Grafik ini membantu menimbang akurasi terhadap biaya komputasi.</div>",
                 kicker="Efficiency Frontier")


def build_spec_panel() -> str:
    classes = "<br>".join(
        f"<span style='color:{CLASS_COLORS[k]};'>■</span> {k}: {escape(v)}" for k, v in LABEL_NAMES.items())
    body = tiles([
        ("Ukuran patch", f"{PS}×{PS} px", "di-resize ke 224×224"),
        ("Jumlah kelas", f"{fc3.NUM_CLASSES}", None),
        ("Kanal input", "tbb_13", "BT IR1 → diduplikasi ke 3 kanal"),
        ("Normalisasi", "180–330 K", "lalu mean/std ImageNet"),
        ("Patch valid", "150–340 K", "tanpa NaN"),
        ("Device", str(fc3.device).upper(), None),
        ("Domain lintang", f"{dec(abs(fc3.LAT_MIN), 2)}–{dec(abs(fc3.LAT_MAX), 2)}°LS", None),
        ("Domain bujur", f"{dec(fc3.LON_MIN, 2)}–{dec(fc3.LON_MAX, 2)}°BT", None),
        ("Musim hujan", "Okt–Mar", "selain itu = kemarau"),
    ]) + f"<div class='tile' style='margin-top:10px;'><div class='k'>Kelas</div><div class='s' style='font-size:12.5px;color:#CBD5E1;line-height:1.8;'>{classes}</div></div>"
    return panel("Spesifikasi Pipeline", body, kicker="System Spec")


def build_class_table(df) -> str:
    n = max(len(df), 1)
    rows = []
    for k in range(4):
        sub = df[df["kelas"] == LABEL_NAMES[k]]
        cnt = len(sub)
        pct = cnt / n * 100
        col = CLASS_COLORS[k]
        conf = fmt_pct(sub["confidence"].mean() * 100) if cnt else "<span class='dim'>—</span>"
        bt = (f"{dec(sub['bt_median_K'].mean())} K<div class='dim' style='font-size:11px;margin-top:2px;'>"
              f"{dec(sub['bt_median_K'].min())}–{dec(sub['bt_median_K'].max())}</div>"
              if cnt else "<span class='dim'>—</span>")
        rows.append(
            f"<tr><td><span class='drow-name'><span class='sw' style='background:{col};'></span>{LABEL_NAMES[k]}</span></td>"
            f"<td class='n'>{fmt_int(cnt)}</td>"
            f"<td><div class='cellbar' style='min-width:120px;'><div class='track'><i style='width:{pct:.1f}%;background:{col};'></i></div>"
            f"<span class='v'>{fmt_pct(pct)}</span></div></td>"
            f"<td class='n'>{conf}</td><td class='n'>{bt}</td></tr>"
        )
    table = ("<div class='tscroll'><table class='dtable'><thead><tr><th>Kelas</th><th>Jumlah</th><th>Proporsi</th>"
             "<th>Conf. rata²</th><th>BT med. (K)</th></tr></thead>"
             f"<tbody>{''.join(rows)}</tbody></table></div>")
    return panel("Ringkasan per Kelas", table, kicker="Class Summary")


def build_zone_table(df) -> str:
    zones = {"jabar_barat": "Jabar Barat (< 106,4°BT)", "jabar_timur": "Jabar Timur (≥ 106,4°BT)"}
    head = "".join(f"<th><span style='color:{CLASS_COLORS[k]};'>■</span> {SHORT_NAMES[k]}</th>" for k in range(4))
    rows = []
    for z, zname in zones.items():
        sub = df[df["zona"] == z]
        tot = len(sub)
        cells = []
        for k in range(4):
            c = int((sub["kelas"] == LABEL_NAMES[k]).sum())
            share = f" <span class='dim'>({fmt_pct(c / tot * 100, 0)})</span>" if tot else ""
            cells.append(f"<td class='n'>{c}{share}</td>")
        rows.append(f"<tr><td>{zname}</td>{''.join(cells)}<td class='n'><b>{tot}</b></td></tr>")
    table = (f"<div class='tscroll'><table class='dtable'><thead><tr><th>Zona bujur</th>{head}<th>Total</th></tr></thead>"
             f"<tbody>{''.join(rows)}</tbody></table></div>")
    return panel("Distribusi per Zona Bujur", table, kicker="Regional Split")


def build_empty_state() -> str:
    steps = H("""
    <div class='steps'>
      <div class='step'><div class='no'>STEP 01</div><div class='t'>Pilih citra</div>
        <div class='d'>Ambil file dari folder <code>sample_data/</code> atau unggah NetCDF Himawari-9 (<code>.nc</code>) di sidebar.</div></div>
      <div class='step'><div class='no'>STEP 02</div><div class='t'>Atur model</div>
        <div class='d'>Pilih arsitektur CNN dan threshold confidence untuk pemilihan patch Grad-CAM.</div></div>
      <div class='step'><div class='no'>STEP 03</div><div class='t'>Jalankan deteksi</div>
        <div class='d'>Tekan <b>Jalankan Deteksi</b>. Peta, statistik, dan Grad-CAM diisi dari hasil inferensi asli.</div></div>
    </div>""")
    return panel("Mulai Deteksi", steps, kicker="Standby · Menunggu Input")


def patches_dataframe(result) -> pd.DataFrame:
    return pd.DataFrame([{
        "baris": p["row"] // PS, "kolom": p["col"] // PS,
        "lintang": p["lat_c"], "bujur": p["lon_c"], "zona": p["region"],
        "bt_median_K": p["bt_median"], "kelas": p["pred_label"],
        "confidence": round(p["confidence"], 4),
    } for p in result["patches"]])


def build_report(result, meta) -> str:
    s = result["stats"]
    status, _ = alert_status(s["count_3"], s["pct_3"])
    lines = [
        "# Laporan Ringkas Deteksi Awan Konvektif",
        f"- Berkas        : {result['filename']}",
        f"- Waktu         : {s['datetime']}  (musim: {s['season']})",
        f"- Sensor        : {SENSOR_TAG}",
        f"- Model         : {ARCH_DISPLAY.get(meta['arch'], meta['arch'])}",
        f"- Threshold Grad-CAM : {meta['threshold']}%",
        f"- Total patch valid  : {s['total_patches']}  (patch {PS}x{PS}, grid {result['n_rows']}x{result['n_cols']})",
        f"- Status siaga (indikatif) : {status}",
        f"- Rata-rata confidence : {s['mean_confidence'] * 100:.1f}%",
        "", "## Distribusi kelas",
    ]
    lines += [f"- {LABEL_NAMES[k]}: {s[f'count_{k}']} patch ({s[f'pct_{k}']:.1f}%)" for k in range(4)]
    gc = result["gradcam"]
    lines += ["", "## Grad-CAM"]
    if "gradcam_map" in gc:
        lines.append(f"- Patch terpilih: {abs(gc['lat_c']):.3f} LS, {gc['lon_c']:.3f} BT, "
                     f"BT median {gc['bt_median']:.2f} K, confidence {gc['confidence']:.3f}")
    else:
        lines.append(f"- {gc.get('info', 'Tidak tersedia')}")
    return "\n".join(lines) + "\n"


def rail_h(no: str, text: str) -> str:
    return f"<div class='rail-h'><b>{no}</b>{text}</div>"


# ════════════════════════════════════════════════════════════════════════
# 9. SIDEBAR — DARK COCKPIT RAIL
# ════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(H("""
    <div class='brand'>
      <div class='brand-mark'></div>
      <div>
        <div class='brand-name'>KONVEKTIF<span>//</span>DETECT</div>
        <div class='brand-sub'>Himawari-9 IR1 · Jawa Barat</div>
      </div>
    </div>"""), unsafe_allow_html=True)

    st.markdown(rail_h("01", "Navigasi"), unsafe_allow_html=True)
    nav = st.radio("Pilih Tampilan", NAV_ITEMS, label_visibility="collapsed")

    st.markdown(rail_h("02", "Sumber Data"), unsafe_allow_html=True)
    source_mode = st.radio("Sumber citra", ["Sampel", "Unggah File (.nc)"],
                           label_visibility="collapsed", horizontal=True)

    src_label, uploaded = None, None
    if source_mode.startswith("Sampel"):
        sample_files = sorted(p.name for p in SAMPLE_DIR.glob("*.nc")) if SAMPLE_DIR.is_dir() else []
        if sample_files:
            src_label = st.selectbox("File sampel", sample_files)
        else:
            st.info("Belum ada file `.nc` di folder `sample_data/`. Letakkan file di sana "
                    "atau pilih “Unggah File (.nc)”.")
    else:
        uploaded = st.file_uploader("Unggah citra Himawari-9 (.nc)", type=["nc"])
        src_label = uploaded.name if uploaded is not None else None

    st.markdown(rail_h("03", "Model & XAI"), unsafe_allow_html=True)
    arch_labels = {arch_label(v): v for v in ARCH_OPTIONS.values()}
    sel_label = st.selectbox("Arsitektur Model CNN", list(arch_labels))
    arch_key = arch_labels[sel_label]
    threshold = st.slider(
        "Threshold Confidence Grad-CAM", min_value=50, max_value=95, value=70, step=1, format="%d%%",
        help="Patch Deep Convection dengan confidence ≥ nilai ini dipertimbangkan untuk Grad-CAM. "
             "Berlaku saat 'Jalankan Deteksi' ditekan.",
    )

    st.markdown(rail_h("04", "Eksekusi"), unsafe_allow_html=True)
    run_clicked = st.button("▶  Jalankan Deteksi", type="primary", **STRETCH)

    _res = st.session_state.get("result")
    st.download_button(
        "⤓  Unduh Laporan Ringkas",
        data=build_report(_res, st.session_state["meta"]) if _res else "",
        file_name="laporan_deteksi_konvektif.md", mime="text/markdown",
        **STRETCH, disabled=_res is None,
    )

    ck_rows = "".join(
        f"<div class='row'><span><span class='dot' style='background:{'#10B981' if ckpt_exists(k) else '#475569'};"
        f"{'box-shadow:0 0 6px #10B981;' if ckpt_exists(k) else ''}'></span>{n}</span>"
        f"<span class='v'>{'siap' if ckpt_exists(k) else 'kosong'}</span></div>"
        for n, k in ARCH_OPTIONS.items()
    )
    st.markdown(rail_h("05", "Telemetri Sistem") + H(f"""
    <div class='rail-sys'>
      <div class='row'><span>Device</span><span class='v'>{escape(str(fc3.device).upper())}</span></div>
      <div class='row'><span>Streamlit</span><span class='v'>{escape(st.__version__)}</span></div>
      {ck_rows}
    </div>"""), unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════
# 10. EKSEKUSI DETEKSI (tombol ditekan)
# ════════════════════════════════════════════════════════════════════════
if run_clicked:
    if src_label is None:
        st.warning("Pilih file sampel atau unggah file `.nc` terlebih dahulu.")
    else:
        tmp_dir = None
        try:
            if uploaded is not None and not source_mode.startswith("Sampel"):
                # Simpan dengan nama asli: timestamp diparse dari nama file (NC_H09_YYYYMMDD_HHMM_*).
                tmp_dir = tempfile.mkdtemp(prefix="konvektif_")
                nc_path = Path(tmp_dir) / Path(uploaded.name).name
                nc_path.write_bytes(uploaded.getbuffer())
            else:
                nc_path = SAMPLE_DIR / src_label

            with st.spinner(f"Memuat model {ARCH_DISPLAY[arch_key]} …"):
                model, cam = load_bundle(arch_key, str(MODEL_DIR))
            with st.spinner("Menjalankan inferensi & Grad-CAM …"):
                res = fc3.run_inference(str(nc_path), model, cam_engine=cam,
                                        conf_threshold=threshold / 100)

            if "error" in res:
                for k in ("result", "meta", "map_html", "gradcam_html"):
                    st.session_state.pop(k, None)
                st.error(res["error"])
            else:
                meta = {"arch": arch_key, "threshold": threshold, "source": src_label}
                # Figure dibuat sekali di sini; perpindahan menu tidak menggambar ulang.
                # Semua panel dibangun DULU, baru disimpan bersamaan, agar state tidak
                # pernah setengah terisi bila rendering gagal.
                with st.spinner("Merender peta & Grad-CAM …"):
                    map_html = build_map_panel(res)
                    gradcam_html = build_gradcam_panel(res, threshold)
                st.session_state.update(result=res, meta=meta, map_html=map_html, gradcam_html=gradcam_html)
                st.rerun()  # perbarui tombol unduh di sidebar dengan hasil terbaru
        except FileNotFoundError as e:
            st.error(f"File tidak ditemukan: {e}")
        except Exception as e:  # noqa: BLE001
            st.error(f"Inferensi gagal — {type(e).__name__}: {e}")
        finally:
            if tmp_dir:
                shutil.rmtree(tmp_dir, ignore_errors=True)

# ════════════════════════════════════════════════════════════════════════
# 11. KONTEN UTAMA
# ════════════════════════════════════════════════════════════════════════
result = st.session_state.get("result")
meta = st.session_state.get("meta")

st.markdown(build_banner(nav, result, meta, arch_key), unsafe_allow_html=True)

# ---------- 11.1 Metrik Komparatif (tidak butuh hasil inferensi) ----------
if nav == "Metrik Komparatif":
    st.markdown(build_comparison_table(), unsafe_allow_html=True)
    col_a, col_b = st.columns([6, 5])
    with col_a:
        st.markdown(build_efficiency_panel(), unsafe_allow_html=True)
    with col_b:
        st.markdown(build_spec_panel(), unsafe_allow_html=True)

# ---------- 11.2 Belum ada hasil ----------
elif result is None or meta is None:
    st.markdown(build_empty_state(), unsafe_allow_html=True)

# ---------- 11.3 Ada hasil: Peta / Statistik ----------
else:
    if (meta["arch"], meta["threshold"], meta["source"]) != (arch_key, threshold, src_label):
        st.info(f"Hasil yang tampil: **{meta['source']}** · {ARCH_DISPLAY[meta['arch']]} · "
                f"threshold {meta['threshold']}%. Pengaturan di sidebar berbeda — "
                f"tekan **Jalankan Deteksi** untuk memperbarui.")

    st.markdown(build_metric_cards(result), unsafe_allow_html=True)

    if nav == "Peta Distribusi Spasial":
        # Figure ilmiah dibuat selebar penuh agar teks tetap terbaca (tidak diskalakan kecil).
        st.markdown(st.session_state["map_html"], unsafe_allow_html=True)
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown(build_distribution_panel(result["stats"]), unsafe_allow_html=True)
        with col_right:
            st.markdown(build_info_panel(result, meta), unsafe_allow_html=True)
        st.markdown(st.session_state["gradcam_html"], unsafe_allow_html=True)

    else:  # Statistik Detail
        df = patches_dataframe(result)
        col_a, col_b = st.columns([4, 6])
        with col_a:
            st.markdown(build_distribution_panel(result["stats"]), unsafe_allow_html=True)
            st.markdown(build_info_panel(result, meta), unsafe_allow_html=True)
        with col_b:
            st.markdown(build_class_table(df), unsafe_allow_html=True)
            st.markdown(build_zone_table(df), unsafe_allow_html=True)
            st.markdown(panel("BT Median vs Confidence per Patch",
                              fig_to_img(make_scatter_figure(result, meta["threshold"]), "Sebaran BT vs confidence")
                              + "<div class='note'>Garis putih putus = isoterm 235 K; garis biru = threshold Grad-CAM. "
                                "Patch Deep Convection dengan BT median jauh di atas 235 K patut diperiksa manual.</div>",
                              kicker="Physical Consistency"), unsafe_allow_html=True)

        st.markdown("<div class='sect'>Detail Seluruh Patch</div>", unsafe_allow_html=True)
        view = df.sort_values("confidence", ascending=False).copy()
        name_to_k = {v: k for k, v in LABEL_NAMES.items()}
        view["kelas"] = view["kelas"].map(lambda s: f"{CLASS_EMOJI[name_to_k[s]]} {s}")
        col_cfg = None
        if hasattr(st, "column_config"):
            cc = st.column_config
            col_cfg = {
                "baris": cc.NumberColumn("Baris", format="%d"),
                "kolom": cc.NumberColumn("Kolom", format="%d"),
                "lintang": cc.NumberColumn("Lintang (°)", format="%.3f"),
                "bujur": cc.NumberColumn("Bujur (°)", format="%.3f"),
                "zona": cc.TextColumn("Zona"),
                "bt_median_K": cc.NumberColumn("BT median (K)", format="%.2f"),
                "kelas": cc.TextColumn("Kelas prediksi"),
                "confidence": cc.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.3f"),
            }
        st.dataframe(view, **STRETCH, hide_index=True, column_config=col_cfg)
        st.download_button("⤓  Unduh CSV Detail Patch", df.to_csv(index=False).encode("utf-8"),
                           file_name="detail_patch.csv", mime="text/csv")
