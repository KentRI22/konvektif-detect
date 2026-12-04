# app.py
# ════════════════════════════════════════════════════════════════════════
# FC4 — Dashboard Pemantauan Kondisi Awan Konvektif Jawa Barat
# Citra Himawari-9 AHI kanal 13 (IR1, 10,4 μm) · Klasifikasi CNN (transfer learning)
#
# Dua tampilan:
#   1. Pemantauan Masyarakat (default) — bahasa awam, auto-load data sampel,
#      kartu kondisi per zona, peta berlabel, unduh ringkasan.
#   2. Eksplorasi Teknis (Peneliti/Penguji) — unggah NetCDF, pilih arsitektur,
#      threshold & Grad-CAM, scatter BT vs confidence, detail patch, evaluasi model.
#
# Backend inferensi `fc3_inference.py` TIDAK diubah; app.py hanya memanggil
# fc3.load_model, fc3.build_cam_engine, fc3.run_inference, fc3.get_best_arch,
# fc3.get_region, fc3.PatchDatasetInfer, dan konstanta fc3.*.
#
# Catatan posisi sistem: prototipe PEMANTAUAN berbasis arsip citra satelit untuk
# edukasi dan riset — BUKAN layanan peringatan dini resmi BMKG.
# ════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import shutil
import tempfile
import threading
from datetime import timedelta
from html import escape
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator, NullFormatter  # noqa: E402

# ════════════════════════════════════════════════════════════════════════
# 1. KONFIGURASI HALAMAN & IMPORT BACKEND
# ════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Pemantauan Awan Jawa Barat — Himawari-9",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

try:
    import fc3_inference as fc3
except Exception as e:  # noqa: BLE001
    st.error(
        f"Gagal mengimpor `fc3_inference.py`: **{type(e).__name__}: {e}**\n\n"
        "Pastikan dependensi terpasang (`pip install -r requirements.txt`) dan "
        "`fc3_inference.py` berada satu folder dengan `app.py`."
    )
    st.stop()

# `use_container_width` deprecated sejak Streamlit 1.52 -> `width="stretch"`.
_ST_VER = tuple(int(x) for x in st.__version__.split(".")[:2] if x.isdigit())
STRETCH = {"width": "stretch"} if _ST_VER >= (1, 52) else {"use_container_width": True}

# ════════════════════════════════════════════════════════════════════════
# 2. KONSTANTA APLIKASI
# ════════════════════════════════════════════════════════════════════════
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"            # best_<arch>.pth + best_arch.txt
SAMPLE_DIR = BASE_DIR / "sample_data"      # berkas .nc sampel (+ skenario.json opsional)
SCENARIO_FILE = SAMPLE_DIR / "skenario.json"
FONT_DIR = BASE_DIR / "assets" / "fonts"   # opsional: .ttf untuk font figure

PS = fc3.PATCH_SIZE
LABEL_NAMES = fc3.LABEL_NAMES              # nama kelas asli (teknis, bahasa Inggris)
DEFAULT_THRESHOLD = 70                     # % — threshold Grad-CAM tampilan publik

ATTRIBUTION = "Prototipe penelitian skripsi · Universitas Pendidikan Indonesia"
SENSOR_TAG = "Himawari-9 AHI · Kanal 13 (IR1) · 10,4 μm"

# Palet urut intensitas (biru → kuning → oranye → merah tua). Telah divalidasi:
# lolos rentang kecerahan, chroma, dan separasi buta warna (ΔE ≥ 11,8) di latar putih.
# Warna TIDAK pernah menjadi satu-satunya pembawa makna: selalu disertai teks label.
CLASS_COLORS = {0: "#3B8BD0", 1: "#D9A520", 2: "#E3521B", 3: "#A01C2E"}
CLASS_ICON = {0: "☀️", 1: "🌥️", 2: "☁️", 3: "⛈️"}

# Nama kelas untuk masyarakat umum (informatif, bukan status bahaya/siaga).
PUBLIC_NAMES = {
    0: "Cerah hingga Berawan Rendah",
    1: "Berawan Menengah",
    2: "Awan Konvektif Sedang",
    3: "Awan Konvektif Tebal (Cumulonimbus)",
}
PUBLIC_SHORT = {0: "Cerah / Berawan Rendah", 1: "Berawan Menengah",
                2: "Konvektif Sedang", 3: "Konvektif Tebal (Cb)"}
TECH_SHORT = {0: "Low / Clear", 1: "Mid-level", 2: "Mod. Conv", 3: "Deep Conv"}
CLASS_RANGE_C = {0: "di atas ±0 °C", 1: "±0 hingga −13 °C", 2: "−13 hingga −38 °C", 3: "di bawah −38 °C"}
CLASS_RANGE_K = {0: "BT ≥ 273 K", 1: "260 ≤ BT < 273 K", 2: "235 ≤ BT < 260 K", 3: "BT < 235 K"}
CLASS_DESC = {
    0: "Puncak awan relatif hangat. Langit cerah atau hanya tertutup awan rendah; "
       "ciri awan konvektif tidak tampak pada citra satelit.",
    1: "Awan lapisan menengah. Belum menunjukkan ciri awan konvektif yang tumbuh menjulang.",
    2: "Awan yang sedang tumbuh menjulang. Awan jenis ini dapat berkembang menjadi awan hujan.",
    3: "Puncak awan sangat tinggi dan dingin, ciri khas awan Cumulonimbus. Awan jenis ini "
       "umumnya dapat disertai hujan deras, petir, dan angin kencang.",
}
# Batas BT median label proksi (identik dengan Tabel pelabelan di naskah Bab III).
PROXY_EDGES_K = (235.0, 260.0, 273.0)

ZONE_ORDER = ("jabar_barat", "jabar_timur")
ZONE_TITLE = {"jabar_barat": "Zona Barat", "jabar_timur": "Zona Timur"}

# Titik acuan kota (koordinat pusat kota, pembulatan ±0,05°) untuk orientasi peta
# dan daftar wilayah yang tercakup tiap zona. show=True -> diberi label di peta.
REF_PLACES = [
    # (nama, lintang, bujur, provinsi, tampil_label)
    ("Serang", -6.120, 106.150, "Banten", True),
    ("Cilegon", -6.002, 106.011, "Banten", False),
    ("Pandeglang", -6.308, 106.106, "Banten", False),
    ("Rangkasbitung", -6.359, 106.249, "Banten", False),
    ("Tangerang", -6.178, 106.630, "Banten", False),
    ("Jakarta", -6.175, 106.827, "DKI Jakarta", True),
    ("Bogor", -6.595, 106.806, "Jawa Barat", True),
    ("Depok", -6.402, 106.794, "Jawa Barat", False),
    ("Bekasi", -6.238, 106.976, "Jawa Barat", False),
    ("Sukabumi", -6.922, 106.927, "Jawa Barat", True),
    ("Pelabuhanratu", -6.987, 106.551, "Jawa Barat", False),
    ("Cianjur", -6.817, 107.142, "Jawa Barat", False),
    ("Karawang", -6.305, 107.301, "Jawa Barat", True),
    ("Purwakarta", -6.556, 107.443, "Jawa Barat", False),
    ("Bandung", -6.917, 107.619, "Jawa Barat", True),
    ("Cimahi", -6.872, 107.542, "Jawa Barat", False),
    ("Subang", -6.571, 107.759, "Jawa Barat", False),
    ("Sumedang", -6.858, 107.920, "Jawa Barat", False),
    ("Garut", -7.218, 107.909, "Jawa Barat", True),
    ("Indramayu", -6.327, 108.325, "Jawa Barat", True),
    ("Majalengka", -6.836, 108.228, "Jawa Barat", False),
    ("Cirebon", -6.706, 108.557, "Jawa Barat", True),
    ("Kuningan", -6.976, 108.483, "Jawa Barat", False),
    ("Tasikmalaya", -7.327, 108.221, "Jawa Barat", True),
    ("Ciamis", -7.326, 108.353, "Jawa Barat", False),
    ("Banjar", -7.370, 108.533, "Jawa Barat", False),
    ("Pangandaran", -7.686, 108.654, "Jawa Barat", True),
]

ARCH_OPTIONS = {"ResNet-50": "resnet50", "VGG-16": "vgg16", "MobileNetV2": "mobilenet_v2"}
ARCH_DISPLAY = {v: k for k, v in ARCH_OPTIONS.items()}

# Metrik evaluasi test set hasil notebook training (persen) — final, tidak diubah.
MODEL_SPECS = {
    "resnet50":     {"accuracy": 91.67, "precision": 90.00, "recall": 89.00, "f1": 88.66, "params_m": 23.52},
    "vgg16":        {"accuracy": 91.67, "precision": 89.00, "recall": 89.00, "f1": 88.81, "params_m": 134.28},
    "mobilenet_v2": {"accuracy": 84.03, "precision": 78.00, "recall": 82.00, "f1": 78.70, "params_m": 2.23},
}
TEST_N = 144          # jumlah patch test set
DATASET_N = 962       # total patch dataset
RECALL_DC_BEST = 94.44  # recall kelas Deep Convection model terpilih (%)

MODE_PUBLIC = "👥  Pemantauan Masyarakat"
MODE_TECH = "🔬  Eksplorasi Teknis (Peneliti / Penguji)"

HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
         "Agustus", "September", "Oktober", "November", "Desember"]

# ── Token visual figure (tema terang) ───────────────────────────────────
FIG_DPI = 150
FIG_BG = "#FFFFFF"
AX_BG = "#F8FAFC"
SPINE = "#CBD5E1"
GRID = "#E2E8F0"
TXT_HI, TXT, TXT_DIM = "#0F172A", "#1E293B", "#475569"
NODATA_BG, NODATA_HATCH = "#F1F5F9", "#CBD5E1"
ISO_K, ISO_C = 235.0, "#0F172A"
BT_VMIN, BT_VMAX = 190.0, 310.0
BT_CMAP, CAM_CMAP = "YlGnBu_r", "inferno"   # BT: makin gelap = makin dingin; saliency sekuensial

if FONT_DIR.is_dir():
    for _f in [*FONT_DIR.glob("*.ttf"), *FONT_DIR.glob("*.otf")]:
        try:
            font_manager.fontManager.addfont(str(_f))
        except Exception:  # noqa: BLE001
            pass


def _pick_font(candidates, fallback):
    names = {f.name for f in font_manager.fontManager.ttflist}
    return next((c for c in candidates if c in names), fallback)


SANS = _pick_font(["Plus Jakarta Sans", "Inter", "Source Sans 3", "Source Sans Pro"], "DejaVu Sans")
MONO = _pick_font(["JetBrains Mono"], "DejaVu Sans Mono")
mpl.rcParams.update({
    "font.family": SANS,
    "font.size": 11,
    "text.color": TXT,
    "axes.labelcolor": TXT_DIM,
    "axes.edgecolor": SPINE,
    "axes.titleweight": 700,
    "xtick.color": TXT_DIM,
    "ytick.color": TXT_DIM,
    "axes.unicode_minus": True,
    "hatch.linewidth": 0.6,
})

# ════════════════════════════════════════════════════════════════════════
# 3. CSS — LIGHT MODE, TIPOGRAFI BESAR, KONTRAS TINGGI
# ════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
  --ink: #0F172A; --ink2: #334155; --ink3: #475569; --line: #E2E8F0; --line2: #CBD5E1;
  --soft: #F8FAFC; --soft2: #EEF3F8; --brand: #0B63B6; --brand-soft: #E8F1FB;
  --sans: 'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, Roboto, sans-serif;
  --mono: 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace;
}
/* Ukuran huruf dasar 18px: semua ukuran rem Streamlit ikut membesar. */
html { font-size: 18px; }
.stApp { background: #FFFFFF; color: var(--ink); font-family: var(--sans); }
.stApp p, .stApp li, .stApp label, .stApp input, .stApp button, .stApp textarea,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp [data-testid="stMarkdownContainer"] { font-family: var(--sans); }
.stApp p, .stApp li { line-height: 1.65; }
.block-container { padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1280px; }
footer { visibility: hidden; }
[data-testid="stSidebar"] { background: var(--soft2); border-right: 1px solid var(--line); }

/* Widget lebih besar & jelas */
[data-testid="stWidgetLabel"] p { font-size: 1rem !important; font-weight: 700; color: var(--ink); }
[role="radiogroup"] label p { font-size: 1rem; font-weight: 600; color: var(--ink); }
[data-baseweb="select"] > div { min-height: 3rem; border-color: var(--line2); }
.stTabs [data-baseweb="tab"] p { font-size: 1rem; font-weight: 700; }
.stDownloadButton button, .stButton button { min-height: 3rem; font-weight: 700; }

/* Pemilih mode di bagian atas */
.st-key-mode_switch [role="radiogroup"] { gap: 10px; flex-wrap: wrap; }
.st-key-mode_switch [role="radiogroup"] > label, .st-key-mode_switch [role="radiogroup"] > div {
  border: 2px solid var(--line2); border-radius: 12px; padding: 10px 16px; margin: 0; background: #fff;
}
.st-key-mode_switch [role="radiogroup"] > label:has(input:checked),
.st-key-mode_switch [role="radiogroup"] > div:has(input:checked) {
  border-color: var(--brand); background: var(--brand-soft);
}

/* Hero */
.hero { display: flex; justify-content: space-between; gap: 20px; flex-wrap: wrap; align-items: flex-end;
        padding: 4px 0 16px; border-bottom: 1px solid var(--line); margin-bottom: 16px; }
.hero-kicker { font-size: .78rem; letter-spacing: .1em; text-transform: uppercase; color: var(--brand); font-weight: 800; }
.hero-title { font-size: 2.05rem; font-weight: 800; letter-spacing: -.02em; line-height: 1.15; margin: 6px 0 6px; color: var(--ink); }
.hero-sub { font-size: 1.05rem; color: var(--ink2); max-width: 760px; }
.hero-side { font-size: .85rem; color: var(--ink3); text-align: left; }

/* Kartu */
.card { position: relative; background: #FFFFFF; border: 1px solid var(--line); border-radius: 16px;
        padding: 20px 22px; margin-bottom: 18px;
        box-shadow: 0 1px 2px rgba(15,23,42,.05), 0 10px 28px -20px rgba(15,23,42,.25); }
.card-head { display: flex; justify-content: space-between; align-items: flex-end; gap: 14px; margin-bottom: 12px; flex-wrap: wrap; }
.kicker { font-size: .74rem; letter-spacing: .1em; text-transform: uppercase; color: var(--brand); font-weight: 800; margin-bottom: 4px; }
.card-title { font-size: 1.22rem; font-weight: 800; color: var(--ink); letter-spacing: -.01em; }
.card-meta { font-size: .82rem; color: var(--ink3); text-align: right; }
.note { font-size: .9rem; color: var(--ink3); line-height: 1.6; margin-top: 12px; }
.note code, .tile code { font-family: var(--mono); font-size: .82rem; color: var(--ink2);
                         background: var(--soft2); padding: 1px 6px; border-radius: 5px; }
.figframe { background: #FFFFFF; border: 1px solid var(--line); border-radius: 12px; padding: 8px; }
.figframe img { width: 100%; height: auto; display: block; }
.mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }

/* Kotak informasi (netral, bukan alarm) */
.info-box { background: #EFF6FF; border: 1px solid #BFDBFE; border-left: 6px solid #2563EB; border-radius: 12px;
            padding: 14px 18px; color: #1E3A5F; font-size: .98rem; line-height: 1.6; margin-bottom: 16px; }
.info-box b { color: #0F2A4A; }
.neutral-box { background: var(--soft); border: 1px solid var(--line); border-radius: 12px; padding: 14px 18px;
               color: var(--ink2); font-size: .95rem; line-height: 1.6; margin-bottom: 16px; }

/* Ringkasan kalimat */
.summary { font-size: 1.15rem; line-height: 1.7; color: var(--ink); }
.summary b { font-weight: 800; }

/* Kartu zona */
.zone { border-left: 10px solid var(--c); }
.zone-name { font-size: 1.35rem; font-weight: 800; color: var(--ink); }
.zone-area { font-size: .9rem; color: var(--ink3); margin-top: 2px; }
.zone-status { display: flex; align-items: center; gap: 12px; margin: 16px 0 6px; }
.zone-icon { font-size: 2.3rem; line-height: 1; }
.zone-label { font-size: 1.45rem; font-weight: 800; color: var(--ink); line-height: 1.25; }
.zone-chip { display: inline-block; width: 16px; height: 16px; border-radius: 4px; background: var(--c);
             margin-right: 8px; vertical-align: -2px; }
.zone-desc { font-size: 1rem; color: var(--ink2); line-height: 1.6; margin: 6px 0 14px; }
.facts { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
.fact { background: var(--soft); border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; }
.fact .k { font-size: .78rem; color: var(--ink3); font-weight: 600; }
.fact .v { font-size: 1.15rem; font-weight: 800; color: var(--ink); margin-top: 2px; font-variant-numeric: tabular-nums; }
.fact .s { font-size: .78rem; color: var(--ink3); }
.places { font-size: .9rem; color: var(--ink2); margin-top: 12px; line-height: 1.6; }
.places b { color: var(--ink); }
.meter { height: 8px; background: var(--line); border-radius: 6px; overflow: hidden; margin-top: 6px; }
.meter > i { display: block; height: 100%; border-radius: 6px; background: var(--ink2); }

/* Legenda kelas (edukasi) */
.legend-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; }
@media (max-width: 1100px) { .legend-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 640px) { .legend-grid { grid-template-columns: 1fr; } .facts { grid-template-columns: 1fr; }
                            .hero-title { font-size: 1.6rem; } }
.lg { border: 1px solid var(--line); border-top: 6px solid var(--c); border-radius: 12px; padding: 14px 16px; background: #fff; }
.lg .t { font-size: 1.02rem; font-weight: 800; color: var(--ink); margin: 6px 0 4px; }
.lg .r { font-size: .85rem; font-weight: 700; color: var(--ink2); }
.lg .d { font-size: .9rem; color: var(--ink2); line-height: 1.55; margin-top: 6px; }
.lg .i { font-size: 1.8rem; }

/* KPI teknis */
.kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-bottom: 18px; }
@media (max-width: 1000px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.kpi { margin-bottom: 0; border-top: 5px solid var(--c); }
.kpi-label { font-size: .8rem; font-weight: 700; color: var(--ink3); text-transform: uppercase; letter-spacing: .06em; }
.kpi-val { font-size: 1.9rem; font-weight: 800; color: var(--ink); margin: 8px 0 4px; font-variant-numeric: tabular-nums;
           white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kpi-val small { font-size: .9rem; color: var(--ink3); font-weight: 600; margin-left: 6px; }
.kpi-sub { font-size: .85rem; color: var(--ink3); }

/* Baris statistik & tile */
.srow { display: flex; justify-content: space-between; gap: 14px; padding: 9px 0; border-bottom: 1px dashed var(--line2); }
.srow:last-child { border-bottom: none; }
.sk { font-size: .92rem; color: var(--ink3); }
.sv { font-size: .92rem; color: var(--ink); font-weight: 600; text-align: right; word-break: break-all;
      font-variant-numeric: tabular-nums; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; margin-top: 14px; }
.tile { background: var(--soft); border: 1px solid var(--line); border-radius: 10px; padding: 11px 13px; }
.tile .k { font-size: .74rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: var(--ink3); }
.tile .v { font-size: 1.05rem; font-weight: 800; color: var(--ink); margin-top: 4px; font-variant-numeric: tabular-nums; }
.tile .s { font-size: .8rem; color: var(--ink3); margin-top: 3px; line-height: 1.45; }

/* Distribusi kelas */
.stack { display: flex; height: 14px; border-radius: 7px; overflow: hidden; gap: 2px; margin: 4px 0 16px; background: var(--line); }
.stack > i { display: block; height: 100%; }
.drow { margin-bottom: 12px; }
.drow-top { display: flex; justify-content: space-between; gap: 10px; font-size: .95rem; margin-bottom: 5px; }
.drow-name { color: var(--ink); font-weight: 600; display: flex; align-items: center; gap: 8px; }
.drow-val { color: var(--ink); font-weight: 700; font-variant-numeric: tabular-nums; }
.sw { width: 12px; height: 12px; border-radius: 3px; flex: none; display: inline-block; }
.track { background: var(--line); border-radius: 5px; height: 8px; overflow: hidden; }
.track > i { display: block; height: 100%; border-radius: 5px; }

/* Tabel data */
.tscroll { overflow-x: auto; }
.dtable { width: 100%; border-collapse: collapse; font-size: .92rem; }
.dtable th { text-align: left; font-size: .76rem; letter-spacing: .06em; text-transform: uppercase; color: var(--ink3);
             font-weight: 800; padding: 10px 12px; border-bottom: 2px solid var(--line2); white-space: nowrap; background: var(--soft); }
.dtable td { padding: 11px 12px; border-bottom: 1px solid var(--line); color: var(--ink); vertical-align: middle; }
.dtable td.n { font-variant-numeric: tabular-nums; white-space: nowrap; }
.dtable tr.best td { background: #FFF7ED; }
.dtable tr.best td:first-child { box-shadow: inset 4px 0 0 #E3521B; }
.badge { font-size: .7rem; letter-spacing: .06em; font-weight: 800; color: #9A3412; background: #FFEDD5;
         border: 1px solid #FDBA74; padding: 2px 8px; border-radius: 999px; margin-left: 8px; text-transform: uppercase; }
.cellbar { display: flex; align-items: center; gap: 10px; min-width: 170px; }
.cellbar .track { flex: 1; }
.cellbar .v { min-width: 70px; text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; }
.top { color: #B45309; font-size: .75rem; margin-left: 3px; }
.dim { color: #64748B; }
.ok { color: #047857; font-weight: 700; }
.sect { font-size: .8rem; letter-spacing: .1em; color: var(--brand); text-transform: uppercase; font-weight: 800;
        margin: 10px 0 10px; display: flex; align-items: center; gap: 10px; }
.sect::after { content: ""; flex: 1; height: 1px; background: var(--line2); }
.foot { font-size: .82rem; color: var(--ink3); border-top: 1px solid var(--line); margin-top: 28px; padding-top: 14px; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════
# 4. HELPER UMUM
# ════════════════════════════════════════════════════════════════════════
def H(s: str) -> str:
    """Rapatkan HTML agar parser Markdown tidak memecah blok."""
    return "\n".join(line.strip() for line in s.splitlines() if line.strip())


def md(html: str) -> None:
    st.markdown(html, unsafe_allow_html=True)


def dec(x, d=1) -> str:
    """Angka desimal gaya Indonesia (koma)."""
    return f"{x:.{d}f}".replace("-", "−").replace(".", ",")


def fmt_int(n) -> str:
    return f"{int(n):,}".replace(",", ".")


def fmt_pct(x, d=1) -> str:
    return dec(x, d) + "%"


def k_to_c(k: float) -> float:
    return float(k) - 273.15


def rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def lat_str(v, d=2) -> str:
    return f"{dec(abs(v), d)}°{'LS' if v < 0 else 'LU'}"


def lon_str(v, d=2) -> str:
    return f"{dec(v, d)}°BT"


def card(title: str, body: str, kicker: str = "", meta: str = "", cls: str = "", style: str = "") -> str:
    head = ""
    if title or kicker or meta:
        head = (f"<div class='card-head'><div>"
                f"{f'<div class=kicker>{kicker}</div>' if kicker else ''}"
                f"{f'<div class=card-title>{title}</div>' if title else ''}</div>"
                f"<div class='card-meta'>{meta}</div></div>")
    return H(f"<div class='card {cls}' style='{style}'>{head}{body}</div>")


def stat_rows(rows) -> str:
    return "".join(f"<div class='srow'><div class='sk'>{k}</div><div class='sv'>{v}</div></div>" for k, v in rows)


def tiles(items) -> str:
    out = []
    for k, v, s in items:
        sub = f"<div class='s'>{s}</div>" if s else ""
        out.append(f"<div class='tile'><div class='k'>{k}</div><div class='v'>{v}</div>{sub}</div>")
    return f"<div class='tiles'>{''.join(out)}</div>"


def png_bytes(fig: Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=FIG_DPI, bbox_inches="tight", pad_inches=0.15,
                facecolor=fig.get_facecolor())
    return buf.getvalue()


def img_html(png: bytes, alt: str) -> str:
    b64 = base64.b64encode(png).decode()
    return f"<div class='figframe'><img alt='{escape(alt)}' src='data:image/png;base64,{b64}'/></div>"


def wib_text(dt_obj, with_day=True) -> str:
    """'Rabu, 15 Januari 2025 pukul 14.00 WIB' dari datetime UTC."""
    if dt_obj is None:
        return "waktu tidak diketahui"
    w = dt_obj + timedelta(hours=7)
    day = f"{HARI[w.weekday()]}, " if with_day else ""
    return f"{day}{w.day} {BULAN[w.month - 1]} {w.year} pukul {w:%H.%M} WIB"


def season_text(season) -> str:
    return {"hujan": "musim hujan", "kemarau": "musim kemarau"}.get(season, "musim tidak diketahui")


def proxy_label(bt_median_k: float) -> int:
    """Label proksi berbasis BT median (aturan pelabelan dataset)."""
    lo, mid, hi = PROXY_EDGES_K
    if bt_median_k < lo:
        return 3
    if bt_median_k < mid:
        return 2
    if bt_median_k < hi:
        return 1
    return 0


def wilson_ci(p: float, n: int, z: float = 1.96):
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def best_arch() -> str | None:
    return fc3.get_best_arch(str(MODEL_DIR))


def ckpt_exists(arch_key: str) -> bool:
    return (MODEL_DIR / f"best_{arch_key}.pth").exists()


def available_archs() -> list[str]:
    return [a for a in fc3.SUPPORTED_ARCHS if ckpt_exists(a)]


def default_arch() -> str | None:
    b = best_arch()
    if b in fc3.SUPPORTED_ARCHS and ckpt_exists(b):
        return b
    av = available_archs()
    return av[0] if av else None


# ════════════════════════════════════════════════════════════════════════
# 5. DATA SAMPEL, MODEL, DAN INFERENSI (SEMUA DI-CACHE)
# ════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False, ttl=120)
def list_samples(sample_dir: str) -> list[dict]:
    """Daftar berkas sampel berurutan waktu, dengan label ramah awam.

    `sample_data/skenario.json` (opsional) memberi judul/keterangan per berkas:
    {"NC_H09_20250114_0700_....nc": {"judul": "...", "keterangan": "...", "default": true}}
    """
    d = Path(sample_dir)
    if not d.is_dir():
        return []
    meta = {}
    sf = d / "skenario.json"
    if sf.exists():
        try:
            meta = json.loads(sf.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            meta = {}
    out = []
    for p in d.glob("*.nc"):
        dt_obj = fc3.parse_datetime(p.name)
        m = meta.get(p.name, {}) if isinstance(meta, dict) else {}
        when = wib_text(dt_obj) if dt_obj else p.name
        season = season_text(fc3.get_season(dt_obj.month)) if dt_obj else ""
        judul = str(m.get("judul", "")).strip()
        label = f"{judul} — {when}" if judul else (f"{when} ({season})" if season else when)
        st_ = p.stat()
        out.append({
            "name": p.name, "path": str(p), "dt": dt_obj, "label": label,
            "keterangan": str(m.get("keterangan", "")).strip(),
            "default": bool(m.get("default", False)),
            "key": ("sample", p.name, int(st_.st_mtime), int(st_.st_size)),
        })
    out.sort(key=lambda s: (s["dt"] is None, s["dt"] or 0, s["name"]))
    return out


def default_sample_index(samples: list[dict]) -> int:
    for i, s in enumerate(samples):
        if s["default"]:
            return i
    return len(samples) - 1   # tanpa penanda: citra terbaru


@st.cache_resource(show_spinner=False, max_entries=3)
def load_bundle(arch: str, model_dir: str):
    """Muat model + engine Grad-CAM sekali per arsitektur."""
    model, arch = fc3.load_model(model_dir=model_dir, arch=arch)
    cam = fc3.build_cam_engine(model, arch)
    return model, cam


@st.cache_resource(show_spinner=False)
def _infer_lock() -> threading.Lock:
    """Satu kunci global: model & hook Grad-CAM dipakai bersama antar-sesi."""
    return threading.Lock()


@st.cache_data(show_spinner=False, max_entries=64)
def _infer_cached(_path: str, key: tuple, arch: str, thr_pct: int) -> dict:
    model, cam = load_bundle(arch, str(MODEL_DIR))
    with _infer_lock():
        return fc3.run_inference(_path, model, cam_engine=cam, conf_threshold=thr_pct / 100)


def run_safe(path: str, key: tuple, arch: str, thr_pct: int) -> dict:
    """Inferensi ter-cache; galat dikembalikan sebagai dict, bukan traceback."""
    try:
        return _infer_cached(path, key, arch, int(thr_pct))
    except FileNotFoundError as e:
        return {"error": f"Berkas model/data tidak ditemukan. {e}", "kind": "missing"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"Inferensi gagal — {type(e).__name__}: {e}", "kind": "runtime"}


@st.cache_data(show_spinner=False, max_entries=64)
def manual_gradcam(rkey: tuple, _result: dict, arch: str, idx: int, target: int) -> np.ndarray:
    """Grad-CAM untuk patch & kelas target pilihan pengguna (memakai engine backend)."""
    model, cam = load_bundle(arch, str(MODEL_DIR))
    p = _result["patches"][idx]
    img_t = fc3.PatchDatasetInfer([p])[0].unsqueeze(0).to(fc3.device)
    with _infer_lock():
        m = cam(input_tensor=img_t, targets=[fc3.ClassifierOutputTarget(int(target))])[0]
    return np.asarray(m, dtype=np.float32)


@st.cache_resource(show_spinner=False)
def load_basemap() -> list:
    """Garis pantai & batas provinsi (Natural Earth via Cartopy) — OPSIONAL.

    Bila cartopy/shapely tidak terpasang atau unduhan gagal, peta tetap tampil
    dengan titik kota sebagai acuan. Nonaktifkan dengan env KONVEKTIF_BASEMAP=0.
    """
    if os.environ.get("KONVEKTIF_BASEMAP", "1") == "0":
        return []
    try:
        import cartopy.io.shapereader as shpreader
        from shapely.geometry import box
    except Exception:  # noqa: BLE001
        return []
    bb = box(fc3.LON_MIN - 0.6, fc3.LAT_MIN - 0.6, fc3.LON_MAX + 0.6, fc3.LAT_MAX + 0.6)
    lines = []

    def _flatten(g):
        if g.is_empty:
            return
        if g.geom_type == "LineString":
            yield np.asarray(g.coords)
        elif g.geom_type == "LinearRing":
            yield np.asarray(g.coords)
        elif g.geom_type == "Polygon":
            yield np.asarray(g.exterior.coords)
        elif hasattr(g, "geoms"):
            for sub in g.geoms:
                yield from _flatten(sub)

    for kind, (res, cat, name) in (("coast", ("10m", "physical", "coastline")),
                                   ("prov", ("10m", "cultural", "admin_1_states_provinces_lines"))):
        try:
            path = shpreader.natural_earth(resolution=res, category=cat, name=name)
            for g in shpreader.Reader(path).geometries():
                if g.intersects(bb):
                    for arr in _flatten(g.intersection(bb)):
                        if len(arr) > 1:
                            lines.append((kind, arr[:, :2]))
        except Exception:  # noqa: BLE001
            continue
    return lines


# ════════════════════════════════════════════════════════════════════════
# 6. GEOMETRI KISI & RINGKASAN ZONA
# ════════════════════════════════════════════════════════════════════════
def _edges(coords, n_pix):
    """Batas tepi (min, max) untuk n_pix piksel dari koordinat pusat piksel."""
    coords = np.asarray(coords, dtype=float)
    res = (coords[-1] - coords[0]) / max(len(coords) - 1, 1)
    a = coords[0] - res / 2
    b = coords[0] + (n_pix - 0.5) * res
    return float(min(a, b)), float(max(a, b))


def domain_extent(result):
    lat, lon = result["lat_jb"], result["lon_jb"]
    h, w = result["bt_jb"].shape
    x0, x1 = _edges(lon, w)
    y0, y1 = _edges(lat, h)
    return x0, x1, y0, y1


def grid_cells(result) -> list[dict]:
    """Semua sel kisi (termasuk yang dibuang) beserta batas geografis & prediksi."""
    lat = np.asarray(result["lat_jb"], dtype=float)
    lon = np.asarray(result["lon_jb"], dtype=float)
    pm, pr = result["patch_map"], result["proba_map"]
    cells = []
    for ri in range(result["n_rows"]):
        y0, y1 = _edges(lat[ri * PS:(ri + 1) * PS], PS)
        for ci in range(result["n_cols"]):
            x0, x1 = _edges(lon[ci * PS:(ci + 1) * PS], PS)
            lon_c = float(result["lon_centers"][ci])
            k = int(pm[ri, ci])
            cells.append({
                "ri": ri, "ci": ci, "x0": x0, "x1": x1, "y0": y0, "y1": y1,
                "lat_c": float(result["lat_centers"][ri]), "lon_c": lon_c,
                "region": fc3.get_region(lon_c), "cls": k,
                "conf": float(pr[ri, ci].max()) if k >= 0 else None,
            })
    return cells


def _in_cell(pl, c) -> bool:
    return c["x0"] <= pl[2] <= c["x1"] and c["y0"] <= pl[1] <= c["y1"]


def places_text(places) -> str:
    """'Jawa Barat: Bogor, Bandung · DKI Jakarta: Jakarta'."""
    groups = {}
    for name, _, _, prov, _ in places:
        groups.setdefault(prov, []).append(name)
    order = ["Jawa Barat", "DKI Jakarta", "Banten"]
    parts = [f"<b>{escape(p)}</b>: {escape(', '.join(groups[p]))}" for p in order if p in groups]
    return " · ".join(parts)


def zone_summaries(result) -> list[dict]:
    cells = grid_cells(result)
    pidx = {(p["row"] // PS, p["col"] // PS): (i, p) for i, p in enumerate(result["patches"])}
    out = []
    for z in ZONE_ORDER:
        zc = [c for c in cells if c["region"] == z]
        if not zc:
            continue
        ext = (min(c["x0"] for c in zc), max(c["x1"] for c in zc),
               min(c["y0"] for c in zc), max(c["y1"] for c in zc))
        places = [pl for pl in REF_PLACES if any(_in_cell(pl, c) for c in zc)]
        items = [pidx[(c["ri"], c["ci"])] for c in zc if (c["ri"], c["ci"]) in pidx]
        info = {"zone": z, "title": ZONE_TITLE[z], "ext": ext, "places": places,
                "n_cells": len(zc), "available": bool(items)}
        if items:
            ps = [p for _, p in items]
            counts = {k: sum(p["pred"] == k for p in ps) for k in range(4)}
            # Kelas terbanyak; bila seri, pilih kelas yang lebih intens (informasi lebih lengkap).
            dom = max(range(4), key=lambda k: (counts[k], k))
            dps = [p for p in ps if p["pred"] == dom]
            info.update({
                "counts": counts, "dom": dom, "n": len(ps),
                "conf": float(np.mean([p["confidence"] for p in dps])),
                "bt_median": float(np.median([p["bt_median"] for p in ps])),
                "patch_idx": [i for i, _ in items],
            })
        out.append(info)
    return out


def uncovered_places(result) -> list:
    x0, x1, y0, y1 = domain_extent(result)
    cells = grid_cells(result)
    return [pl for pl in REF_PLACES
            if x0 <= pl[2] <= x1 and y0 <= pl[1] <= y1 and not any(_in_cell(pl, c) for c in cells)]


# ════════════════════════════════════════════════════════════════════════
# 7. HELPER FIGURE (Matplotlib OO API, tema terang)
# ════════════════════════════════════════════════════════════════════════
def _ticks(ax, size=10):
    ax.tick_params(which="both", colors=TXT_DIM, labelsize=size, length=3, width=0.7)


def _style_axes(ax, grid=True):
    ax.set_facecolor(AX_BG)
    for s in ax.spines.values():
        s.set_color(SPINE)
        s.set_linewidth(0.9)
    if grid:
        ax.grid(True, which="major", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    _ticks(ax)


def _geo_axes(ax, lon_step=1.0, lat_step=0.5, d=1):
    _style_axes(ax, grid=False)
    ax.xaxis.set_major_locator(MultipleLocator(lon_step))
    ax.yaxis.set_major_locator(MultipleLocator(lat_step))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: lon_str(v, d)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: lat_str(v, d)))
    ax.grid(True, which="major", color=(0.06, 0.09, 0.16, 0.10), lw=0.7, ls=(0, (3, 3)), zorder=5)
    ax.set_aspect("equal")


def _halo(artist, width=3.0, color="white"):
    eff = [pe.withStroke(linewidth=width, foreground=color)]
    try:
        artist.set_path_effects(eff)
    except AttributeError:
        for c in getattr(artist, "collections", []):
            c.set_path_effects(eff)


def _iso_contour(ax, x, y, z, level=ISO_K, lw=1.4, ls="solid", color=ISO_C) -> bool:
    finite = z[np.isfinite(z)]
    if not (finite.size and finite.min() < level < finite.max()):
        return False
    cs = ax.contour(x, y, np.ma.masked_invalid(z), levels=[level], colors=color,
                    linewidths=lw, linestyles=ls, zorder=6)
    _halo(cs, lw + 2.2)
    return True


def _hatch_bg(ax, x0, x1, y0, y1):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=NODATA_BG, edgecolor=NODATA_HATCH,
                           hatch="////", lw=0, zorder=0))


def _titles(ax, left, right=""):
    ax.set_title(left, loc="left", color=TXT_HI, fontsize=13, fontweight=700, pad=10)
    if right:
        ax.set_title(right, loc="right", color=TXT_DIM, fontsize=10, pad=10)


def _tag(ax, x, y, text, ha="left", va="top", size=10):
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=size, color=TXT_HI, zorder=12,
            linespacing=1.5, bbox=dict(boxstyle="round,pad=0.45", facecolor=(1, 1, 1, 0.92),
                                       edgecolor=SPINE, lw=0.8))


def _cbar(fig, im, cax, label, orientation="vertical", extend="neither"):
    cb = fig.colorbar(im, cax=cax, orientation=orientation, extend=extend)
    cb.outline.set_edgecolor(SPINE)
    cb.outline.set_linewidth(0.8)
    _ticks(cax, 9.5)
    cb.set_label(label, color=TXT_DIM, fontsize=10)
    return cb


def _draw_basemap(ax, lines):
    for kind, arr in lines:
        if kind == "coast":
            ax.plot(arr[:, 0], arr[:, 1], color="#334155", lw=1.0, zorder=7, solid_capstyle="round")
        else:
            ax.plot(arr[:, 0], arr[:, 1], color="#64748B", lw=0.8, ls=(0, (4, 2)), zorder=7)


def _draw_places(ax, extent, label_size=10, only_labeled=False):
    x0, x1, y0, y1 = extent
    for name, la, lo, _, show in REF_PLACES:
        if not (x0 <= lo <= x1 and y0 <= la <= y1):
            continue
        if only_labeled and not show:
            continue
        ax.plot(lo, la, marker="o", ms=5.5 if show else 3.8, mfc=TXT_HI, mec="white", mew=1.2, zorder=9)
        if show:
            t = ax.text(lo + 0.04, la + 0.03, name, fontsize=label_size, fontweight=700, color=TXT_HI,
                        zorder=10, ha="left", va="bottom")
            _halo(t, 3.2)


def _text_on(hex_color: str) -> str:
    """Warna teks (gelap/terang) yang terbaca di atas warna isi."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    lum = 0.2126 * r ** 2.2 + 0.7152 * g ** 2.2 + 0.0722 * b ** 2.2
    return TXT_HI if lum > 0.28 else "#FFFFFF"


# ════════════════════════════════════════════════════════════════════════
# 8. FIGURE — TAMPILAN PUBLIK
# ════════════════════════════════════════════════════════════════════════
def make_public_map(result) -> Figure:
    """Peta kondisi awan per sel kisi/zona dengan titik kota sebagai acuan."""
    ext = domain_extent(result)
    x0, x1, y0, y1 = ext
    aspect = (y1 - y0) / max(x1 - x0, 1e-9)
    fig = Figure(figsize=(9.5, 9.5 * aspect + 1.9), facecolor=FIG_BG)
    ax = fig.add_axes([0.08, 0.24, 0.9, 0.68])
    _geo_axes(ax)
    _hatch_bg(ax, x0, x1, y0, y1)
    cells = grid_cells(result)
    many = len(cells) > 8
    for c in cells:
        w, h = c["x1"] - c["x0"], c["y1"] - c["y0"]
        if c["cls"] >= 0:
            col = CLASS_COLORS[c["cls"]]
            ax.add_patch(Rectangle((c["x0"], c["y0"]), w, h, facecolor=col, alpha=0.80,
                                   edgecolor="white", lw=2.5, zorder=2))
        else:
            ax.add_patch(Rectangle((c["x0"], c["y0"]), w, h, facecolor="#E2E8F0",
                                   edgecolor="white", lw=2.5, zorder=2))
        if many:
            continue
        zone = ZONE_TITLE.get(c["region"], c["region"]).upper()
        if c["cls"] >= 0:
            body = f"{zone}\n{PUBLIC_SHORT[c['cls']]}\nkeyakinan model {dec(c['conf'] * 100, 0)}%"
        else:
            body = f"{zone}\nData tidak valid"
        # Kotak label di bagian bawah sel agar tidak menutupi kota-kota utama.
        ax.text(c["x0"] + w / 2, c["y0"] + h * 0.035, body, ha="center", va="bottom", fontsize=12,
                fontweight=700, color=TXT_HI, linespacing=1.4, zorder=11,
                bbox=dict(boxstyle="round,pad=0.55", facecolor=(1, 1, 1, 0.94), edgecolor=SPINE, lw=0.8))
    _draw_basemap(ax, load_basemap())
    _draw_places(ax, ext, label_size=10.5)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    _titles(ax, "Kondisi awan per zona", wib_text(result.get("dt_obj")))

    handles = [Patch(facecolor=CLASS_COLORS[k], edgecolor="white", label=PUBLIC_NAMES[k]) for k in range(4)]
    handles.append(Patch(facecolor=NODATA_BG, edgecolor=NODATA_HATCH, hatch="////",
                         label="Di luar kisi analisis model"))
    handles.append(Line2D([], [], marker="o", ls="none", mfc=TXT_HI, mec="white", ms=6, label="Kota (acuan)"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
               fontsize=11.5, labelcolor=TXT, handlelength=1.6, handleheight=1.1, columnspacing=1.8)
    return fig


def make_public_bt(result) -> Figure:
    """Citra suhu puncak awan (°C) — bahasa awam."""
    bt = result["bt_jb"]
    lat, lon = result["lat_jb"], result["lon_jb"]
    ext = domain_extent(result)
    x0, x1, y0, y1 = ext
    origin = "upper" if lat[0] > lat[-1] else "lower"
    bt_c = bt - 273.15
    aspect = (y1 - y0) / max(x1 - x0, 1e-9)
    fig = Figure(figsize=(9.5, 9.5 * aspect + 1.7), facecolor=FIG_BG)
    ax = fig.add_axes([0.07, 0.2, 0.9, 0.7])
    _geo_axes(ax)
    _hatch_bg(ax, x0, x1, y0, y1)
    cmap = mpl.colormaps[BT_CMAP].with_extremes(bad=(0, 0, 0, 0))
    im = ax.imshow(bt_c, cmap=cmap, vmin=BT_VMIN - 273.15, vmax=BT_VMAX - 273.15, origin=origin,
                   extent=[x0, x1, y0, y1], interpolation="nearest", zorder=1)
    _iso_contour(ax, lon, lat, bt_c, level=ISO_K - 273.15, lw=1.6)
    for c in grid_cells(result):
        ax.add_patch(Rectangle((c["x0"], c["y0"]), c["x1"] - c["x0"], c["y1"] - c["y0"], fill=False,
                               edgecolor=TXT_HI, lw=1.2, ls=(0, (5, 3)), zorder=8))
    _draw_basemap(ax, load_basemap())
    _draw_places(ax, ext, label_size=10, only_labeled=True)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    _titles(ax, "Suhu puncak awan dari satelit", "Kanal inframerah 10,4 μm")
    cax = fig.add_axes([0.15, 0.085, 0.7, 0.035])
    cb = _cbar(fig, im, cax, "Suhu puncak awan (°C) — makin biru tua = makin dingin & makin tinggi",
               orientation="horizontal", extend="both")
    cb.ax.axvline(ISO_K - 273.15, color=ISO_C, lw=1.6)
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: dec(v, 0)))
    return fig


# ════════════════════════════════════════════════════════════════════════
# 9. FIGURE — TAMPILAN TEKNIS
# ════════════════════════════════════════════════════════════════════════
def make_tech_map(result) -> Figure:
    """A: prediksi 4 kelas per patch; B: BT IR1 (K) + isoterm 235 K."""
    patch_map, proba_map, bt = result["patch_map"], result["proba_map"], result["bt_jb"]
    lat, lon = result["lat_jb"], result["lon_jb"]
    stats = result["stats"]
    h, w = bt.shape
    n_rows, n_cols = patch_map.shape
    origin = "upper" if lat[0] > lat[-1] else "lower"
    lon_lo, lon_hi = _edges(lon, w)
    lat_lo, lat_hi = _edges(lat, h)
    px0, px1 = _edges(lon, n_cols * PS) if n_cols else (lon_lo, lon_lo)
    py0, py1 = _edges(lat, n_rows * PS) if n_rows else (lat_lo, lat_lo)
    cw, ch = (px1 - px0) / max(n_cols, 1), (py1 - py0) / max(n_rows, 1)

    aspect = (lat_hi - lat_lo) / max(lon_hi - lon_lo, 1e-9)
    fig_h = max(4.0, 4.5 * aspect + 2.1)
    fig = Figure(figsize=(11.0, fig_h), facecolor=FIG_BG)
    gs = fig.add_gridspec(1, 2, left=0.07, right=0.91, top=1 - 0.55 / fig_h, bottom=1.25 / fig_h, wspace=0.22)
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    for ax in (ax1, ax2):
        _geo_axes(ax)
        _hatch_bg(ax, lon_lo, lon_hi, lat_lo, lat_hi)

    cmap = ListedColormap([CLASS_COLORS[k] for k in range(4)])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    if n_rows and n_cols:
        ax1.imshow(np.ma.masked_less(patch_map, 0), cmap=cmap, norm=norm, origin=origin,
                   extent=[px0, px1, py0, py1], interpolation="nearest", zorder=1)
        if n_cols > 1:
            ax1.vlines([px0 + k * cw for k in range(1, n_cols)], py0, py1, colors="white", lw=2.0, zorder=2)
        if n_rows > 1:
            ax1.hlines([py0 + k * ch for k in range(1, n_rows)], px0, px1, colors="white", lw=2.0, zorder=2)
        if n_rows * n_cols <= 72:
            for ri in range(n_rows):
                for ci in range(n_cols):
                    k = int(patch_map[ri, ci])
                    if k < 0:
                        continue
                    x = px0 + (ci + 0.5) * cw
                    y = (py1 - (ri + 0.78) * ch) if origin == "upper" else (py0 + (ri + 0.22) * ch)
                    ax1.text(x, y, f"{TECH_SHORT[k]}\n{dec(float(proba_map[ri, ci].max()), 3)}",
                             ha="center", va="center", fontsize=10, fontweight=700,
                             color=_text_on(CLASS_COLORS[k]), zorder=4, linespacing=1.3)
    _iso_contour(ax1, lon, lat, bt, lw=1.1, ls="dashed")
    _tag(ax1, 0.015, 0.975,
         f"Deep Conv {dec(stats['pct_3'])}% (n={stats['count_3']})\n"
         f"Konvektif (2+3) {dec(stats['pct_2'] + stats['pct_3'])}% · valid {stats['total_patches']}")
    _titles(ax1, "A   Prediksi kelas CNN per patch", stats["datetime"])

    bt_cmap = mpl.colormaps[BT_CMAP].with_extremes(bad=(0, 0, 0, 0))
    im = ax2.imshow(bt, cmap=bt_cmap, vmin=BT_VMIN, vmax=BT_VMAX, origin=origin,
                    extent=[lon_lo, lon_hi, lat_lo, lat_hi], interpolation="nearest", zorder=1)
    has_iso = _iso_contour(ax2, lon, lat, bt, lw=1.5)
    finite = bt[np.isfinite(bt)]
    if finite.size:
        frac = float((finite < ISO_K).mean() * 100)
        _tag(ax2, 0.015, 0.975, f"BT min  {dec(float(finite.min()))} K\nBT maks {dec(float(finite.max()))} K\n"
                                f"BT<235 K {dec(frac)}% piksel")
    else:
        _tag(ax2, 0.015, 0.975, "Tidak ada piksel valid")
    if not has_iso:
        _tag(ax2, 0.985, 0.03, "tidak ada piksel BT < 235 K", ha="right", va="bottom", size=9)
    cax = ax2.inset_axes([1.03, 0.0, 0.03, 1.0])
    cb = _cbar(fig, im, cax, "Brightness Temperature IR1 (K)", extend="both")
    cb.ax.axhline(ISO_K, color=ISO_C, lw=1.4)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    _titles(ax2, "B   Brightness Temperature IR1", "Band 13 · 10,4 μm")
    for ax in (ax1, ax2):
        ax.set_xlim(lon_lo, lon_hi)
        ax.set_ylim(lat_lo, lat_hi)

    handles = [Patch(facecolor=CLASS_COLORS[k], edgecolor="none", label=f"{k}: {LABEL_NAMES[k]}") for k in range(4)]
    handles.append(Patch(facecolor=NODATA_BG, edgecolor=NODATA_HATCH, hatch="////", label="Tanpa data / dibuang / sisa tepi"))
    iso = Line2D([], [], color=ISO_C, lw=1.5, label="Isoterm 235 K")
    handles.append(iso)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
               fontsize=10.5, labelcolor=TXT, handlelength=1.5, handleheight=1.0, columnspacing=1.6)
    return fig


def _cam_to_patch(cam, n=PS):
    hh, ww = cam.shape
    if hh % n == 0 and ww % n == 0:
        return cam.reshape(n, hh // n, n, ww // n).mean(axis=(1, 3))
    iy = ((np.arange(n) + 0.5) * hh / n).astype(int)
    ix = ((np.arange(n) + 0.5) * ww / n).astype(int)
    return cam[np.ix_(iy, ix)]


def find_patch_index(result, lat_c, lon_c, idx=None):
    patches = result["patches"]
    if isinstance(idx, (int, np.integer)) and 0 <= idx < len(patches):
        p = patches[idx]
        if p["lat_c"] == lat_c and p["lon_c"] == lon_c:
            return int(idx)
    for i, p in enumerate(patches):
        if p["lat_c"] == lat_c and p["lon_c"] == lon_c:
            return i
    return None


def gradcam_geometry(result, p, cam):
    """Geometri & statistik saliency untuk patch `p` dan peta Grad-CAM `cam`."""
    r, c = p["row"], p["col"]
    lat_p = np.asarray(result["lat_jb"][r:r + PS], dtype=float)
    lon_p = np.asarray(result["lon_jb"][c:c + PS], dtype=float)
    raw = np.asarray(p["patch_raw"], dtype=float)
    cam = np.asarray(cam, dtype=float)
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


def make_gradcam_figure(geo, target_cls: int, conf: float) -> Figure:
    """A: BT patch (K); B: saliency Grad-CAM; C: overlay saliency di atas BT."""
    raw, cam, ext, origin = geo["raw"], geo["cam"], geo["extent"], geo["origin"]
    lat_p, lon_p = geo["lat_p"], geo["lon_p"]
    plat, plon = geo["peak"]
    p = geo["patch"]
    fig = Figure(figsize=(11.5, 4.9), facecolor=FIG_BG)
    gs = fig.add_gridspec(1, 3, left=0.06, right=0.985, top=0.9, bottom=0.22, wspace=0.34)
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax in axs:
        _style_axes(ax, grid=False)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: lon_str(v, 2)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: lat_str(v, 2)))
        _ticks(ax, 9)

    im_a = axs[0].imshow(raw, cmap=BT_CMAP, vmin=BT_VMIN, vmax=BT_VMAX, origin=origin, extent=ext,
                         interpolation="nearest")
    _iso_contour(axs[0], lon_p, lat_p, raw, lw=1.3)
    _titles(axs[0], "A   Citra termal IR1", f"median {dec(p['bt_median'])} K")

    im_b = axs[1].imshow(cam, cmap=CAM_CMAP, vmin=0, vmax=1, origin=origin, extent=ext, interpolation="bilinear")
    cs = axs[1].contour(cam, levels=[0.5], colors="white", linewidths=1.1, linestyles="dashed",
                        extent=ext, origin=origin)
    _halo(cs, 2.6, color="#0F172A")
    mk = axs[1].plot(plon, plat, marker="+", ms=16, mew=2.4, color="white", zorder=8)[0]
    mk.set_path_effects([pe.withStroke(linewidth=4.5, foreground="#0F172A")])
    _titles(axs[1], "B   Saliency Grad-CAM", f"kelas target {target_cls}")

    axs[2].imshow(raw, cmap="gray_r", vmin=BT_VMIN, vmax=BT_VMAX, origin=origin, extent=ext, interpolation="nearest")
    rgba_cam = mpl.colormaps[CAM_CMAP](cam)
    rgba_cam[..., 3] = np.clip((cam - 0.2) / 0.8, 0, 1) * 0.8
    axs[2].imshow(rgba_cam, origin=origin, extent=ext, interpolation="bilinear")
    cs2 = axs[2].contour(cam, levels=[0.5], colors="white", linewidths=1.1, extent=ext, origin=origin)
    _halo(cs2, 2.6, color="#0F172A")
    _iso_contour(axs[2], lon_p, lat_p, raw, lw=1.1, ls="dashed")
    _titles(axs[2], "C   Overlay spasial", f"p(kelas {target_cls}) = {dec(conf, 3)}")

    for ax, im, lab in ((axs[0], im_a, "Brightness Temperature (K)"),
                        (axs[1], im_b, "Relevansi Grad-CAM (ternormalisasi 0–1)"),
                        (axs[2], im_b, "Saliency di atas BT abu-abu (dingin = terang)")):
        cax = ax.inset_axes([0.0, -0.2, 1.0, 0.045])
        cb = _cbar(fig, im, cax, lab, orientation="horizontal")
        if im is im_a:
            cb.ax.axvline(ISO_K, color=ISO_C, lw=1.3)
            cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
        else:
            cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: dec(v, 1)))
    return fig


def make_scatter_figure(points: pd.DataFrame, thr_pct: int, title_note: str = "") -> Figure:
    """BT median patch vs confidence, diwarnai kelas prediksi; garis = batas label proksi."""
    fig = Figure(figsize=(8.6, 4.6), facecolor=FIG_BG)
    ax = fig.add_subplot(111)
    _style_axes(ax)
    for k in range(4):
        sub = points[points["pred"] == k]
        if sub.empty:
            continue
        ax.scatter(sub["bt_median"], sub["confidence"], s=64, color=CLASS_COLORS[k], edgecolors="white",
                   linewidths=1.0, label=f"{k}: {TECH_SHORT[k]} (n={len(sub)})", zorder=4)
    for edge in PROXY_EDGES_K:
        ln = ax.axvline(edge, color=TXT_DIM, lw=1.0, ls=(0, (4, 3)), zorder=3)
        _halo(ln, 2.5)
        ax.text(edge, 1.065, f"{edge:.0f} K", color=TXT_DIM, fontsize=9, ha="center", va="bottom")
    ax.axhline(thr_pct / 100, color="#0B63B6", lw=1.1, ls=(0, (2, 2)), zorder=2)
    ax.text(0.995, thr_pct / 100, f"threshold Grad-CAM {thr_pct}% ", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=9, color="#0B63B6")
    ax.set_ylim(0.0, 1.06)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: dec(v, 1)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.set_xlabel("BT median patch (K) — garis putus = batas label proksi", fontsize=10)
    ax.set_ylabel("Confidence prediksi", fontsize=10)
    if title_note:
        ax.set_title(title_note, loc="left", fontsize=11, color=TXT_HI, pad=18)
    leg = ax.legend(loc="lower left", fontsize=9, frameon=True, ncol=2, labelcolor=TXT)
    leg.get_frame().set_facecolor((1, 1, 1, 0.92))
    leg.get_frame().set_edgecolor(SPINE)
    fig.tight_layout()
    return fig


def make_efficiency_figure() -> Figure:
    """Akurasi test vs jumlah parameter (log) dengan IK 95% Wilson."""
    best = best_arch() or "resnet50"
    fig = Figure(figsize=(7.4, 4.4), facecolor=FIG_BG)
    ax = fig.add_subplot(111)
    _style_axes(ax)
    ax.set_xscale("log")
    accs = []
    for key, name in ARCH_DISPLAY.items():
        sp = MODEL_SPECS[key]
        if sp["accuracy"] is None:
            continue
        x, y = sp["params_m"], sp["accuracy"]
        is_best = key == best
        col = CLASS_COLORS[3] if is_best else CLASS_COLORS[0]
        lo, hi = wilson_ci(y / 100, TEST_N)
        accs += [lo * 100, hi * 100]
        ax.errorbar(x, y, yerr=[[y - lo * 100], [hi * 100 - y]], fmt="none", ecolor=col,
                    elinewidth=1.4, capsize=5, zorder=3)
        ax.scatter([x], [y], s=120, color=col, edgecolors="white", linewidths=1.5, zorder=4)
        f1 = f" · F1 {dec(sp['f1'], 2)}%" if sp["f1"] is not None else ""
        # Label tengah (ResNet-50) di kiri titik agar tidak bertumpuk dengan VGG-16 pada akurasi yang sama.
        left = key == "resnet50"
        t = ax.annotate(f"{name}{' (terpilih)' if is_best else ''}\nakurasi {dec(y, 2)}%{f1}", (x, y),
                        xytext=(-12 if left else 12, -6), textcoords="offset points", fontsize=9.5,
                        color=TXT_HI, fontweight=700 if is_best else 500, va="top",
                        ha="right" if left else "left", zorder=5)
        _halo(t, 3)
    if accs:
        ax.set_ylim(min(accs) - 3, min(100, max(accs) + 3))
    ax.set_xlim(1.2, 500)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} jt"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Jumlah parameter (juta, skala log)", fontsize=10)
    ax.set_ylabel(f"Akurasi test (n = {TEST_N}) ± IK 95%", fontsize=10)
    fig.tight_layout()
    return fig


@st.cache_data(show_spinner=False, max_entries=96)
def cached_png(kind: str, rkey: tuple, _result: dict | None = None, extra: tuple = ()) -> bytes:
    """Render figure sekali per (jenis, hasil, parameter) — menu berpindah tanpa render ulang."""
    if kind == "public_map":
        fig = make_public_map(_result)
    elif kind == "public_bt":
        fig = make_public_bt(_result)
    elif kind == "tech_map":
        fig = make_tech_map(_result)
    elif kind == "gradcam":
        idx, target, conf, arch = extra
        p = _result["patches"][idx]
        cam = (_result["gradcam"]["gradcam_map"] if arch is None
               else manual_gradcam(rkey, _result, arch, idx, target))
        fig = make_gradcam_figure(gradcam_geometry(_result, p, cam), target, conf)
    elif kind == "scatter":
        (thr,) = extra
        pts = pd.DataFrame([{"bt_median": p["bt_median"], "confidence": p["confidence"], "pred": p["pred"]}
                            for p in _result["patches"]])
        fig = make_scatter_figure(pts, thr)
    elif kind == "efficiency":
        fig = make_efficiency_figure()
    else:
        raise ValueError(kind)
    return png_bytes(fig)


# ════════════════════════════════════════════════════════════════════════
# 10. KOMPONEN HTML — PUBLIK
# ════════════════════════════════════════════════════════════════════════
def build_hero() -> str:
    return H(f"""
    <div class='hero'>
      <div>
        <div class='hero-kicker'>Prototipe Penelitian · Arsip Citra Satelit Himawari-9</div>
        <div class='hero-title'>Pemantauan Kondisi Awan Jawa Barat</div>
        <div class='hero-sub'>Melihat sebaran awan konvektif (awan yang tumbuh menjulang, termasuk Cumulonimbus)
          dari citra satelit cuaca, dibantu kecerdasan buatan.</div>
      </div>
      <div class='hero-side'>{escape(SENSOR_TAG)}<br>{escape(ATTRIBUTION)}</div>
    </div>""")


def build_disclaimer() -> str:
    return H("""
    <div class='info-box'>
      ℹ️ <b>Ini sistem pemantauan informatif, bukan peringatan dini resmi.</b>
      Aplikasi ini adalah prototipe penelitian yang membaca <b>arsip</b> citra satelit (bukan data langsung/real-time)
      untuk keperluan edukasi dan riset. Untuk prakiraan dan peringatan cuaca resmi, rujuk BMKG melalui
      <b>bmkg.go.id</b> atau aplikasi <b>Info BMKG</b>.
    </div>""")


def build_summary(result, zones, sample) -> str:
    when = wib_text(result.get("dt_obj"))
    parts = []
    for z in zones:
        if z["available"]:
            parts.append(f"<b>{z['title']}</b> tampak <b>{escape(PUBLIC_NAMES[z['dom']])}</b>")
        else:
            parts.append(f"<b>{z['title']}</b> tidak memiliki data valid")
    sentence = "; ".join(parts) if parts else "tidak ada zona yang dapat dianalisis"
    any_cb = any(z["available"] and z["dom"] == 3 for z in zones)
    extra = ""
    if any_cb:
        extra = ("<div class='note' style='font-size:.98rem;color:#334155;'>Awan konvektif tebal umumnya dapat "
                 "disertai hujan deras, petir, dan angin kencang di sekitarnya. Karena data ini adalah arsip, "
                 "gunakan informasi resmi BMKG untuk kondisi saat ini.</div>")
    ket = (f"<div class='note' style='font-size:.98rem;'><b>Tentang kejadian ini:</b> {escape(sample['keterangan'])}</div>"
           if sample and sample.get("keterangan") else "")
    season = season_text(result["stats"]["season"]) if result.get("dt_obj") else ""
    body = (f"<div class='summary'>Pada <b>{escape(when)}</b>{f' ({season})' if season else ''}, "
            f"citra satelit Himawari-9 menunjukkan {sentence}.</div>{ket}{extra}")
    return card("Ringkasan kondisi awan", body, kicker="Hasil pemantauan")


def build_zone_card(z) -> str:
    x0, x1, _, _ = z["ext"]
    area = f"Bujur {dec(x0, 2)}–{dec(x1, 2)}°BT"
    jabar = [pl for pl in z["places"] if pl[3] == "Jawa Barat"]
    places = places_text(z["places"]) or "—"
    note = ""
    if z["places"] and not jabar:
        note = ("<div class='note'>Zona ini berada di tepi barat kotak analisis dan sebagian besar mencakup "
                "wilayah Banten serta Selat Sunda, bukan wilayah Provinsi Jawa Barat.</div>")
    if not z["available"]:
        body = (f"<div class='zone-name'>{z['title']}</div><div class='zone-area'>{area}</div>"
                f"<div class='zone-desc' style='margin-top:14px;'>Data citra pada zona ini tidak valid "
                f"(piksel kosong atau di luar rentang suhu wajar), sehingga tidak dianalisis.</div>"
                f"<div class='places'>Mencakup sekitar — {places}</div>{note}")
        return card("", body, cls="zone", style="--c:#94A3B8;")
    k = z["dom"]
    col = CLASS_COLORS[k]
    bt = z["bt_median"]
    conf = z["conf"] * 100
    mix = ""
    if z["n"] > 1:
        mix = " · ".join(f"{PUBLIC_SHORT[c]} {z['counts'][c]}" for c in range(4) if z["counts"][c])
        mix = f"<div class='note'>Komposisi {z['n']} kotak analisis: {mix}</div>"
    body = H(f"""
      <div class='zone-name'>{z['title']}</div>
      <div class='zone-area'>{area}</div>
      <div class='zone-status'><span class='zone-icon'>{CLASS_ICON[k]}</span>
        <span class='zone-label'><span class='zone-chip'></span>{escape(PUBLIC_NAMES[k])}</span></div>
      <div class='zone-desc'>{escape(CLASS_DESC[k])}</div>
      <div class='facts'>
        <div class='fact'><div class='k'>Suhu puncak awan (nilai tengah)</div>
          <div class='v'>{dec(k_to_c(bt), 0)} °C</div><div class='s'>{dec(bt, 1)} K</div></div>
        <div class='fact'><div class='k'>Keyakinan model</div>
          <div class='v'>{dec(conf, 0)}%</div><div class='meter'><i style='width:{conf:.0f}%;'></i></div></div>
      </div>
      {mix}
      <div class='places'>Mencakup sekitar — {places}</div>{note}""")
    return card("", body, cls="zone", style=f"--c:{col};")


def build_class_legend() -> str:
    items = []
    for k in range(4):
        items.append(
            f"<div class='lg' style='--c:{CLASS_COLORS[k]};'><div class='i'>{CLASS_ICON[k]}</div>"
            f"<div class='t'>{escape(PUBLIC_NAMES[k])}</div>"
            f"<div class='r'>Suhu puncak awan {CLASS_RANGE_C[k]}</div>"
            f"<div class='d'>{escape(CLASS_DESC[k])}</div></div>")
    return card("Arti setiap kategori awan", f"<div class='legend-grid'>{''.join(items)}</div>"
                "<div class='note'>Satelit mengukur suhu di puncak awan. Makin tinggi awan tumbuh, makin dingin "
                "puncaknya — karena itu suhu yang sangat rendah menjadi ciri awan konvektif tebal.</div>",
                kicker="Panduan membaca")


def public_report(result, zones, sample) -> str:
    when = wib_text(result.get("dt_obj"))
    lines = [
        "# Ringkasan Pemantauan Kondisi Awan — Jawa Barat",
        "",
        f"Waktu citra   : {when}",
        f"Musim         : {season_text(result['stats']['season'])}",
        f"Sumber data   : {SENSOR_TAG} (arsip)",
        f"Berkas        : {result.get('filename', '-')}",
    ]
    if sample and sample.get("keterangan"):
        lines.append(f"Keterangan    : {sample['keterangan']}")
    lines += ["", "## Kondisi per zona"]
    for z in zones:
        x0, x1, _, _ = z["ext"]
        cities = ", ".join(pl[0] for pl in z["places"]) or "-"
        if z["available"]:
            lines.append(f"- {z['title']} (bujur {x0:.2f}–{x1:.2f}°BT; sekitar {cities}): "
                         f"{PUBLIC_NAMES[z['dom']]} — suhu puncak awan ± {k_to_c(z['bt_median']):.0f} °C, "
                         f"keyakinan model {z['conf'] * 100:.0f}%")
        else:
            lines.append(f"- {z['title']} (bujur {x0:.2f}–{x1:.2f}°BT): data tidak valid")
    unc = uncovered_places(result)
    if unc:
        lines += ["", "Wilayah di dalam kotak citra yang belum tercakup kisi analisis: "
                  + ", ".join(pl[0] for pl in unc) + "."]
    lines += ["", "## Arti kategori"]
    lines += [f"- {PUBLIC_NAMES[k]} ({CLASS_RANGE_C[k]}): {CLASS_DESC[k]}" for k in range(4)]
    lines += [
        "", "## Catatan penting",
        "Aplikasi ini adalah prototipe pemantauan kondisi awan berbasis arsip citra satelit untuk edukasi "
        "dan riset (skripsi). Aplikasi ini BUKAN layanan peringatan dini resmi. Untuk prakiraan dan "
        "peringatan cuaca resmi, rujuk BMKG (www.bmkg.go.id atau aplikasi Info BMKG).",
        "", ATTRIBUTION,
    ]
    return "\n".join(lines) + "\n"


# ════════════════════════════════════════════════════════════════════════
# 11. KOMPONEN HTML — TEKNIS
# ════════════════════════════════════════════════════════════════════════
def build_tech_kpis(result, arch) -> str:
    s = result["stats"]
    n_cells = max(result["n_rows"] * result["n_cols"], 1)
    cov = s["total_patches"] / n_cells * 100
    c3 = CLASS_COLORS[3]
    return H(f"""
    <div class='kpi-grid'>
      <div class='card kpi' style='--c:#0B63B6;'><div class='kpi-label'>Patch valid</div>
        <div class='kpi-val'>{fmt_int(s['total_patches'])}<small>/ {fmt_int(n_cells)} sel</small></div>
        <div class='kpi-sub'>Kisi {result['n_rows']}×{result['n_cols']} · patch {PS}×{PS} px · cakupan {fmt_pct(cov)}</div></div>
      <div class='card kpi' style='--c:{c3};'><div class='kpi-label'>Patch Deep Convection</div>
        <div class='kpi-val'>{fmt_int(s['count_3'])}<small>{fmt_pct(s['pct_3'])}</small></div>
        <div class='kpi-sub'>Moderate {fmt_int(s['count_2'])} ({fmt_pct(s['pct_2'])})</div></div>
      <div class='card kpi' style='--c:#D9A520;'><div class='kpi-label'>Rata-rata confidence</div>
        <div class='kpi-val'>{fmt_pct(s['mean_confidence'] * 100)}</div>
        <div class='kpi-sub'>max softmax per patch</div></div>
      <div class='card kpi' style='--c:#334155;'><div class='kpi-label'>Inferensi</div>
        <div class='kpi-val'>{dec(result['elapsed_sec'], 2)}<small>detik</small></div>
        <div class='kpi-sub'>{escape(ARCH_DISPLAY.get(arch, arch))} · {escape(str(fc3.device).upper())} · {escape(s['datetime'])}</div></div>
    </div>""")


def build_distribution_panel(stats) -> str:
    seg = "".join(f"<i style='width:{stats[f'pct_{k}']:.2f}%;background:{CLASS_COLORS[k]};'></i>"
                  for k in range(4) if stats[f"pct_{k}"] > 0)
    rows = []
    for k in range(4):
        pct, cnt = stats[f"pct_{k}"], stats[f"count_{k}"]
        col = CLASS_COLORS[k]
        rows.append(
            f"<div class='drow'><div class='drow-top'>"
            f"<span class='drow-name'><span class='sw' style='background:{col};'></span>{k}: {LABEL_NAMES[k]}</span>"
            f"<span class='drow-val'>{fmt_int(cnt)} · {fmt_pct(pct)}</span></div>"
            f"<div class='track'><i style='width:{pct:.1f}%;background:{col};'></i></div></div>")
    return card("Komposisi 4 kelas", f"<div class='stack'>{seg}</div>{''.join(rows)}",
                kicker="Distribusi", meta=f"n = {fmt_int(stats['total_patches'])} patch")


def build_info_panel(result, arch, thr) -> str:
    stats, bt = result["stats"], result["bt_jb"]
    rows = stat_rows([
        ("Berkas", escape(result["filename"])),
        ("Waktu (UTC)", escape(stats["datetime"])),
        ("Musim (dari timestamp)", season_text(stats["season"]).capitalize()),
        ("Dimensi crop (piksel)", f"{bt.shape[0]} × {bt.shape[1]}"),
        ("BT min / maks citra", f"{dec(float(np.nanmin(bt)))} / {dec(float(np.nanmax(bt)))} K"),
        ("Model", escape(ARCH_DISPLAY.get(arch, arch))),
        ("Threshold Grad-CAM", f"{thr}%"),
        ("Device", escape(str(fc3.device).upper())),
    ])
    return card("Ringkasan citra & inferensi", rows, kicker="Telemetri")


def build_class_table(df) -> str:
    n = max(len(df), 1)
    rows = []
    for k in range(4):
        sub = df[df["kelas_id"] == k]
        cnt = len(sub)
        pct = cnt / n * 100
        col = CLASS_COLORS[k]
        conf = fmt_pct(sub["confidence"].mean() * 100) if cnt else "<span class='dim'>—</span>"
        bt = (f"{dec(sub['bt_median_K'].mean())} K <span class='dim'>({dec(sub['bt_median_K'].min())}–"
              f"{dec(sub['bt_median_K'].max())})</span>" if cnt else "<span class='dim'>—</span>")
        rows.append(
            f"<tr><td><span class='drow-name'><span class='sw' style='background:{col};'></span>{k}: {LABEL_NAMES[k]}</span></td>"
            f"<td class='n'>{fmt_int(cnt)}</td><td class='n'>{fmt_pct(pct)}</td>"
            f"<td class='n'>{conf}</td><td class='n'>{bt}</td></tr>")
    table = ("<div class='tscroll'><table class='dtable'><thead><tr><th>Kelas</th><th>Jumlah</th><th>Proporsi</th>"
             "<th>Conf. rata²</th><th>BT median</th></tr></thead>"
             f"<tbody>{''.join(rows)}</tbody></table></div>")
    return card("Ringkasan per kelas", table, kicker="Class summary")


def build_zone_table(df) -> str:
    head = "".join(f"<th><span class='sw' style='background:{CLASS_COLORS[k]};'></span> {TECH_SHORT[k]}</th>"
                   for k in range(4))
    rows = []
    for z in ZONE_ORDER:
        sub = df[df["zona"] == z]
        tot = len(sub)
        cells = "".join(f"<td class='n'>{int((sub['kelas_id'] == k).sum())}</td>" for k in range(4))
        rows.append(f"<tr><td>{ZONE_TITLE[z]} <span class='dim'>({'< ' if z == 'jabar_barat' else '≥ '}106,4°BT)</span></td>"
                    f"{cells}<td class='n'><b>{tot}</b></td></tr>")
    table = (f"<div class='tscroll'><table class='dtable'><thead><tr><th>Zona</th>{head}<th>Total</th></tr></thead>"
             f"<tbody>{''.join(rows)}</tbody></table></div>")
    return card("Distribusi per zona bujur", table, kicker="Regional split")


def _cellbar(v, is_top=False, best_row=False):
    if v is None:
        return "<span class='dim'>—</span>"
    fill = "#E3521B" if best_row else "#3B8BD0"
    mark = "<span class='top'>▲</span>" if is_top else ""
    return (f"<div class='cellbar'><div class='track'><i style='width:{min(v, 100):.2f}%;background:{fill};'></i></div>"
            f"<span class='v'>{fmt_pct(v, 2)}{mark}</span></div>")


def build_comparison_table() -> str:
    best = best_arch() or "resnet50"
    tops = {m: max(sp[m] for sp in MODEL_SPECS.values() if sp[m] is not None)
            for m in ("accuracy", "precision", "recall", "f1")}
    rows = []
    for key, name in ARCH_DISPLAY.items():
        sp = MODEL_SPECS[key]
        is_best = key == best
        top = {m: sp[m] is not None and sp[m] == tops[m] for m in tops}

        def plain(m):
            return ("<span class='dim'>—</span>" if sp[m] is None
                    else fmt_pct(sp[m], 2) + ("<span class='top'>▲</span>" if top[m] else ""))

        lo, hi = wilson_ci(sp["accuracy"] / 100, TEST_N)
        badge = "<span class='badge'>Terpilih</span>" if is_best else ""
        ckpt = "<span class='ok'>✓ tersedia</span>" if ckpt_exists(key) else "<span class='dim'>✗ belum ada</span>"
        rows.append(
            f"<tr class='{'best' if is_best else ''}'><td><b>{name}</b>{badge}</td>"
            f"<td>{_cellbar(sp['accuracy'], top['accuracy'], is_best)}</td>"
            f"<td class='n'>{plain('precision')}</td><td class='n'>{plain('recall')}</td>"
            f"<td>{_cellbar(sp['f1'], top['f1'], is_best)}</td>"
            f"<td class='n'>{dec(sp['params_m'], 1)} jt</td>"
            f"<td class='n'>{dec(lo * 100)}–{dec(hi * 100)}%</td><td class='n'>{ckpt}</td></tr>")
    table = (
        "<div class='tscroll'><table class='dtable'><thead><tr><th>Arsitektur</th><th>Akurasi</th>"
        "<th>Precision (macro)</th><th>Recall (macro)</th><th>F1 (macro)</th><th>Parameter</th>"
        "<th>IK 95% akurasi</th><th>Checkpoint</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
        f"<div class='note'>▲ = nilai tertinggi per metrik (seri ditandai semua). Test set n = {TEST_N} patch dari "
        f"dataset {fmt_int(DATASET_N)} patch; IK 95% = interval Wilson. Recall kelas Deep Convection model terpilih "
        f"{dec(RECALL_DC_BEST, 2)}%. Model terpilih dibaca dari <code>models/best_arch.txt</code>. Selisih beberapa "
        "poin persen pada n = 144 belum tentu bermakna secara statistik; uji McNemar dianjurkan untuk perbandingan berpasangan.</div>")
    return card("Evaluasi komparatif arsitektur transfer learning", table,
                kicker="Model benchmark", meta="metrik test set dari notebook training")


def build_spec_panel() -> str:
    classes = "<br>".join(f"<span class='sw' style='background:{CLASS_COLORS[k]};'></span> {k}: "
                          f"{escape(LABEL_NAMES[k])} — {CLASS_RANGE_K[k]}" for k in range(4))
    body = tiles([
        ("Ukuran patch", f"{PS}×{PS} px", "di-resize ke 224×224"),
        ("Kanal input", "tbb_13", "BT IR1 → diduplikasi 3 kanal"),
        ("Normalisasi", "180–330 K", "lalu mean/std ImageNet"),
        ("Patch valid", "150–340 K", "tanpa NaN"),
        ("Domain lintang", f"{dec(abs(fc3.LAT_MIN), 2)}–{dec(abs(fc3.LAT_MAX), 2)}°LS", None),
        ("Domain bujur", f"{dec(fc3.LON_MIN, 2)}–{dec(fc3.LON_MAX, 2)}°BT", None),
        ("Batas zona", "106,4°BT", "barat < · timur ≥"),
        ("Musim hujan", "Okt–Mar", "selain itu kemarau"),
        ("Device", escape(str(fc3.device).upper()), None),
    ]) + (f"<div class='tile' style='margin-top:10px;'><div class='k'>Kelas & label proksi</div>"
          f"<div class='s' style='font-size:.9rem;color:#1E293B;line-height:1.9;'>{classes}</div></div>")
    return card("Spesifikasi pipeline", body, kicker="System spec")


def patches_dataframe(result) -> pd.DataFrame:
    rows = []
    for p in result["patches"]:
        px = proxy_label(p["bt_median"])
        rows.append({
            "baris": p["row"] // PS, "kolom": p["col"] // PS, "zona": p["region"],
            "lintang": p["lat_c"], "bujur": p["lon_c"], "bt_median_K": p["bt_median"],
            "kelas_id": int(p["pred"]), "kelas": p["pred_label"], "confidence": round(p["confidence"], 4),
            "label_proksi_BT": int(px), "sesuai_proksi": bool(px == p["pred"]),
            **{f"p_{k}": round(float(p["proba"][k]), 4) for k in range(4)},
        })
    return pd.DataFrame(rows)


def tech_report(result, arch, thr) -> str:
    s = result["stats"]
    lines = [
        "# Laporan Teknis Deteksi Awan Konvektif (Himawari-9 IR1)",
        f"- Berkas        : {result['filename']}",
        f"- Waktu         : {s['datetime']}  (musim: {s['season']})",
        f"- Sensor        : {SENSOR_TAG}",
        f"- Model         : {ARCH_DISPLAY.get(arch, arch)}",
        f"- Threshold Grad-CAM : {thr}%",
        f"- Patch valid   : {s['total_patches']} (patch {PS}x{PS}, kisi {result['n_rows']}x{result['n_cols']})",
        f"- Rata-rata confidence : {s['mean_confidence'] * 100:.1f}%",
        f"- Waktu inferensi : {result['elapsed_sec']:.2f} s ({fc3.device})",
        "", "## Distribusi kelas",
    ]
    lines += [f"- {k}: {LABEL_NAMES[k]}: {s[f'count_{k}']} patch ({s[f'pct_{k}']:.1f}%)" for k in range(4)]
    lines += ["", "## Prediksi per patch"]
    for p in result["patches"]:
        lines.append(f"- {ZONE_TITLE.get(p['region'], p['region'])} ({abs(p['lat_c']):.3f} LS, {p['lon_c']:.3f} BT): "
                     f"{p['pred_label']} · conf {p['confidence']:.3f} · BT median {p['bt_median']:.2f} K · "
                     f"label proksi {proxy_label(p['bt_median'])}")
    gc = result["gradcam"]
    lines += ["", "## Grad-CAM (otomatis)"]
    if "gradcam_map" in gc:
        lines.append(f"- Patch: {abs(gc['lat_c']):.3f} LS, {gc['lon_c']:.3f} BT · BT median {gc['bt_median']:.2f} K · "
                     f"confidence {gc['confidence']:.3f} · kandidat {gc.get('n_candidates', 1)}")
    else:
        lines.append(f"- {gc.get('info', 'Tidak tersedia')}")
    lines += ["", "Catatan: prototipe pemantauan berbasis arsip data satelit untuk riset; bukan peringatan dini resmi."]
    return "\n".join(lines) + "\n"


# ════════════════════════════════════════════════════════════════════════
# 12. TAMPILAN 1 — PEMANTAUAN MASYARAKAT (DEFAULT, AUTO-LOAD)
# ════════════════════════════════════════════════════════════════════════
def show_setup_problem(msg: str, detail: str = "") -> None:
    md(card("Data belum dapat ditampilkan",
            f"<div class='zone-desc'>{escape(msg)}</div>"
            + (f"<div class='note'>{detail}</div>" if detail else ""),
            kicker="Informasi"))


def render_public() -> None:
    samples = list_samples(str(SAMPLE_DIR))
    arch = default_arch()
    if not samples:
        show_setup_problem("Belum ada citra contoh yang tersedia.",
                           "Pengelola: letakkan berkas <code>.nc</code> Himawari-9 di folder <code>sample_data/</code>.")
        return
    if arch is None:
        show_setup_problem("Model kecerdasan buatan belum tersedia di server.",
                           "Pengelola: salin <code>best_&lt;arch&gt;.pth</code> dan <code>best_arch.txt</code> "
                           "ke folder <code>models/</code>.")
        return

    names = [s["name"] for s in samples]
    if st.session_state.get("public_sample") not in names:
        st.session_state["public_sample"] = names[default_sample_index(samples)]
    by_name = {s["name"]: s for s in samples}
    st.selectbox("Pilih waktu / kejadian cuaca yang ingin dilihat", names, key="public_sample",
                 format_func=lambda n: by_name[n]["label"],
                 help="Daftar ini berisi citra satelit arsip yang telah disiapkan peneliti.")
    sample = by_name[st.session_state["public_sample"]]

    with st.spinner("Membaca citra satelit dan menganalisis awan …"):
        result = run_safe(sample["path"], sample["key"], arch, DEFAULT_THRESHOLD)
    if "error" in result:
        show_setup_problem("Citra ini tidak dapat dianalisis. Silakan pilih waktu lain.",
                           escape(result["error"]))
        return
    # Auto-load: hasil disimpan di session_state agar langsung tersedia tanpa tombol.
    st.session_state["public_result"] = result
    rkey = (sample["key"], arch, DEFAULT_THRESHOLD)
    zones = zone_summaries(result)

    md(build_summary(result, zones, sample))
    if zones:
        cols = st.columns(len(zones))
        for col, z in zip(cols, zones):
            with col:
                md(build_zone_card(z))

    unc = uncovered_places(result)
    unc_note = ""
    if unc:
        unc_note = (" Wilayah bergaris miring belum dianalisis model karena berada di sisa tepi kisi "
                    f"(antara lain {escape(', '.join(pl[0] for pl in unc))}).")
    map_png = cached_png("public_map", rkey, result)
    md(card("Peta kondisi awan", img_html(map_png, "Peta kondisi awan per zona Jawa Barat")
            + "<div class='note'><b>Cara membaca:</b> setiap kotak berwarna adalah satu area analisis "
              f"(±{dec(PS * 0.05 * 111, 0)} × {dec(PS * 0.05 * 111, 0)} km) yang diberi satu kategori oleh model. "
              "Kategori berlaku untuk seluruh kotak, bukan untuk titik kota tertentu. Titik hitam adalah kota "
              f"sebagai patokan lokasi.{unc_note}</div>",
            kicker="Peta", meta=escape(wib_text(result.get("dt_obj")))))

    bt_png = cached_png("public_bt", rkey, result)
    md(card("Citra satelit: suhu puncak awan", img_html(bt_png, "Citra suhu puncak awan")
            + "<div class='note'>Warna biru tua menunjukkan puncak awan yang sangat dingin dan tinggi. "
              "Garis hitam tebal menandai batas −38 °C, ambang yang lazim dipakai untuk mengenali puncak "
              "awan konvektif tebal. Kotak bergaris putus adalah area analisis model.</div>",
            kicker="Data satelit"))

    md(build_class_legend())

    c1, c2 = st.columns(2)
    with c1:
        st.download_button("⤓  Unduh ringkasan (teks)", public_report(result, zones, sample).encode("utf-8"),
                           file_name=f"ringkasan_awan_{Path(sample['name']).stem}.md", mime="text/markdown",
                           **STRETCH)
    with c2:
        st.download_button("⤓  Unduh peta (gambar PNG)", map_png,
                           file_name=f"peta_awan_{Path(sample['name']).stem}.png", mime="image/png", **STRETCH)

    with st.expander("❓ Pertanyaan umum"):
        md(H(f"""
        <div class='zone-desc'><b>Apakah ini peringatan dini cuaca?</b><br>
        Bukan. Ini prototipe penelitian yang menampilkan kondisi awan dari citra satelit arsip. Peringatan dini
        cuaca resmi di Indonesia dikeluarkan oleh BMKG.</div>
        <div class='zone-desc'><b>Dari mana datanya?</b><br>
        Dari satelit cuaca Himawari-9 milik Jepang, kanal inframerah 10,4 μm, yang mengukur suhu puncak awan.
        Data diproses ulang dari arsip, sehingga bukan kondisi saat ini.</div>
        <div class='zone-desc'><b>Seberapa tepat hasilnya?</b><br>
        Pada pengujian dengan {TEST_N} contoh area, model terbaik mengelompokkan
        {dec(MODEL_SPECS['resnet50']['accuracy'], 1)}% contoh ke kategori yang sama dengan label rujukan.
        Label rujukan itu sendiri ditentukan dari suhu puncak awan, bukan dari pengamatan hujan di darat,
        sehingga kategori di sini menggambarkan <b>jenis awan</b>, bukan memastikan hujan terjadi di lokasi Anda.</div>
        <div class='zone-desc'><b>Mengapa petanya kotak-kotak besar?</b><br>
        Model menganalisis citra dalam kotak berukuran sekitar
        {dec(PS * 0.05 * 111, 0)} km. Jadi hasilnya menggambarkan kondisi umum satu kawasan, bukan per kota
        atau per kecamatan.</div>"""))


# ════════════════════════════════════════════════════════════════════════
# 13. TAMPILAN 2 — EKSPLORASI & EVALUASI TEKNIS
# ════════════════════════════════════════════════════════════════════════
def _tech_controls():
    """Kontrol teknis: sumber data, arsitektur, threshold. Return (path, key, label, arch, thr, tmp_dir)."""
    samples = list_samples(str(SAMPLE_DIR))
    c1, c2, c3 = st.columns([5, 3, 3])
    path = key = label = tmp_dir = None
    with c1:
        src = st.radio("Sumber citra", ["Berkas sampel", "Unggah NetCDF (.nc)"], horizontal=True, key="tech_src")
        if src == "Berkas sampel":
            if samples:
                names = [s["name"] for s in samples]
                if st.session_state.get("tech_sample") not in names:
                    st.session_state["tech_sample"] = st.session_state.get("public_sample", names[-1]) \
                        if st.session_state.get("public_sample") in names else names[default_sample_index(samples)]
                st.selectbox("Berkas sampel", names, key="tech_sample")
                s = next(x for x in samples if x["name"] == st.session_state["tech_sample"])
                path, key, label = s["path"], s["key"], s["name"]
            else:
                st.info("Folder `sample_data/` belum berisi berkas `.nc`.")
        else:
            up = st.file_uploader("Unggah citra Himawari-9 (NC_H09_YYYYMMDD_HHMM_*.nc)", type=["nc"], key="tech_upload")
            if up is not None:
                data = up.getvalue()
                sig = hashlib.sha1(data).hexdigest()
                # Simpan dengan nama asli: timestamp diparse dari nama berkas.
                tmp_dir = tempfile.mkdtemp(prefix="konvektif_")
                p = Path(tmp_dir) / Path(up.name).name
                p.write_bytes(data)
                path, key, label = str(p), ("upload", up.name, sig), up.name
    with c2:
        av = available_archs()
        opts = list(fc3.SUPPORTED_ARCHS)
        best = best_arch()
        if st.session_state.get("tech_arch") not in opts:
            st.session_state["tech_arch"] = default_arch() or opts[0]

        def _fmt(a):
            tag = " (terpilih)" if a == best else ""
            miss = "" if a in av else " — checkpoint belum ada"
            return f"{ARCH_DISPLAY[a]}{tag}{miss}"
        st.selectbox("Arsitektur CNN", opts, key="tech_arch", format_func=_fmt)
    with c3:
        st.slider("Threshold confidence Grad-CAM", min_value=50, max_value=95, value=DEFAULT_THRESHOLD, step=1,
                  format="%d%%", key="tech_thr",
                  help="Patch Deep Convection dengan confidence ≥ nilai ini menjadi kandidat Grad-CAM otomatis.")
    return path, key, label, st.session_state["tech_arch"], int(st.session_state["tech_thr"]), tmp_dir


def _render_gradcam_section(result, rkey, arch, thr):
    gc = result["gradcam"]
    # — Grad-CAM otomatis (backend): patch Deep Convection ber-confidence tertinggi ≥ threshold —
    if "gradcam_map" in gc:
        idx = find_patch_index(result, gc["lat_c"], gc["lon_c"], gc.get("patch_idx"))
        if idx is not None:
            p = result["patches"][idx]
            png = cached_png("gradcam", rkey, result, (idx, 3, float(gc["confidence"]), None))
            geo = gradcam_geometry(result, p, gc["gradcam_map"])
            plat, plon = geo["peak"]
            contrast = "—"
            if geo["bt_hi"] is not None and geo["bt_lo"] is not None:
                contrast = f"{dec(geo['bt_hi'])} / {dec(geo['bt_lo'])} K"
            meta_tiles = tiles([
                ("Pusat patch", f"{lat_str(gc['lat_c'], 3)}<br>{lon_str(gc['lon_c'], 3)}", ZONE_TITLE.get(p["region"])),
                ("BT median · min", f"{dec(gc['bt_median'], 2)} K", f"min patch {dec(geo['bt_min'], 2)} K"),
                ("Confidence Deep Conv", fmt_pct(gc["confidence"] * 100, 2),
                 f"{gc.get('n_candidates', 1)} kandidat ≥ threshold; dipilih tertinggi"),
                ("Puncak saliency", f"{lat_str(plat, 3)}<br>{lon_str(plon, 3)}", "tanda + pada panel B"),
                ("Area saliency ≥ 0,5", fmt_pct(geo["hi_frac"]), "fraksi luas patch"),
                ("BT rata² saliency tinggi / rendah", contrast, "cek fisis: area relevan seharusnya lebih dingin"),
            ])
            md(card("Grad-CAM otomatis — patch Deep Convection", img_html(png, "Grad-CAM tiga panel") + meta_tiles
                    + "<div class='note'>Saliency menunjukkan area yang paling mendorong skor kelas, bukan bukti kausal "
                      "fisis. Resolusi efektif dibatasi feature map layer target (ResNet-50/MobileNetV2: 7×7, ≈4,6 piksel "
                      "patch per sel; VGG-16: 14×14), sehingga peta tampak halus karena interpolasi.</div>",
                    kicker="Explainable AI · otomatis", meta=f"threshold ≥ {thr}%"))
    else:
        md(card("Grad-CAM otomatis — patch Deep Convection",
                f"<div class='zone-desc'>{escape(gc.get('info', 'Grad-CAM tidak tersedia.'))}</div>"
                "<div class='note'>Turunkan threshold, atau gunakan Grad-CAM manual di bawah untuk patch & kelas mana pun.</div>",
                kicker="Explainable AI · otomatis", meta=f"threshold ≥ {thr}%"))

    # — Grad-CAM manual: pilih patch & kelas target —
    patches = result["patches"]
    if not patches:
        return
    st.markdown("<div class='sect'>Grad-CAM manual (pilih patch & kelas target)</div>", unsafe_allow_html=True)
    m1, m2 = st.columns([3, 2])
    with m1:
        idx = st.selectbox(
            "Patch", list(range(len(patches))), key=f"gc_idx_{rkey}",
            format_func=lambda i: (f"{ZONE_TITLE.get(patches[i]['region'], patches[i]['region'])} · baris "
                                   f"{patches[i]['row'] // PS}, kolom {patches[i]['col'] // PS} · prediksi "
                                   f"{TECH_SHORT[patches[i]['pred']]} ({dec(patches[i]['confidence'], 3)})"))
    with m2:
        target = st.selectbox("Kelas target", list(range(4)), index=int(patches[idx]["pred"]),
                              key=f"gc_cls_{rkey}_{idx}", format_func=lambda k: f"{k}: {LABEL_NAMES[k]}")
    p = patches[idx]
    try:
        png = cached_png("gradcam", rkey, result, (idx, int(target), float(p["proba"][target]), arch))
        md(card(f"Grad-CAM manual — kelas {target} ({LABEL_NAMES[target]})", img_html(png, "Grad-CAM manual"),
                kicker="Explainable AI · manual",
                meta=f"{ZONE_TITLE.get(p['region'])} · BT median {dec(p['bt_median'], 2)} K"))
    except Exception as e:  # noqa: BLE001
        st.warning(f"Grad-CAM manual gagal — {type(e).__name__}: {e}")


def _render_batch_section(arch, thr):
    samples = list_samples(str(SAMPLE_DIR))
    md(card("Konsistensi prediksi lintas seluruh berkas sampel",
            "<div class='zone-desc' style='font-size:.95rem;'>Menjalankan model pada semua berkas di "
            "<code>sample_data/</code> lalu membandingkan prediksi dengan label proksi BT median "
            "(aturan pelabelan dataset). Berguna untuk memeriksa konsistensi fisis prediksi. "
            "<b>Bukan pengganti evaluasi test set</b>: berkas sampel bisa saja termasuk data latih.</div>",
            kicker="Batch", meta=f"{len(samples)} berkas · {ARCH_DISPLAY.get(arch, arch)} · thr {thr}%"))
    if not samples:
        return
    bkey = ("batch", arch, thr, tuple(s["key"] for s in samples))
    if st.button("▶  Jalankan untuk semua berkas sampel", key="batch_run", type="primary"):
        rows, errs = [], []
        bar = st.progress(0.0, text="Memproses …")
        for i, s in enumerate(samples):
            r = run_safe(s["path"], s["key"], arch, thr)
            if "error" in r:
                errs.append(f"{s['name']}: {r['error']}")
            else:
                for p in r["patches"]:
                    rows.append({
                        "berkas": s["name"], "waktu_utc": r["stats"]["datetime"], "musim": r["stats"]["season"],
                        "zona": p["region"], "bt_median": p["bt_median"], "pred": int(p["pred"]),
                        "confidence": float(p["confidence"]), "proksi": proxy_label(p["bt_median"]),
                    })
            bar.progress((i + 1) / len(samples), text=f"Memproses {i + 1}/{len(samples)}")
        bar.empty()
        st.session_state["batch"] = {"key": bkey, "df": pd.DataFrame(rows), "errs": errs}
    b = st.session_state.get("batch")
    if not b or b["key"] != bkey:
        st.caption("Tekan tombol di atas untuk memulai. Hasil per berkas di-cache.")
        return
    df = b["df"]
    for e in b["errs"]:
        st.warning(e)
    if df.empty:
        st.info("Tidak ada patch valid dari berkas sampel.")
        return
    agree = float((df["pred"] == df["proksi"]).mean() * 100)
    md(tiles([
        ("Patch dianalisis", fmt_int(len(df)), f"dari {df['berkas'].nunique()} berkas"),
        ("Kesesuaian dgn label proksi", fmt_pct(agree), "pred == kelas dari BT median"),
        ("Rata-rata confidence", fmt_pct(df["confidence"].mean() * 100), None),
        ("Prediksi Deep Conv", fmt_int((df["pred"] == 3).sum()), None),
    ]))
    md(card("BT median vs confidence (semua berkas sampel)",
            img_html(png_bytes(make_scatter_figure(df.rename(columns={"bt_median": "bt_median"}), thr)),
                     "Scatter seluruh sampel")
            + "<div class='note'>Titik yang warnanya tidak sesuai dengan pita BT di antara garis putus menunjukkan "
              "prediksi yang berbeda dari label proksi — layak diperiksa manual.</div>",
            kicker="Physical consistency"))
    cm = pd.crosstab(df["proksi"].map(lambda k: f"{k}: {TECH_SHORT[k]}"),
                     df["pred"].map(lambda k: f"{k}: {TECH_SHORT[k]}"),
                     rownames=["Label proksi (BT)"], colnames=["Prediksi"], dropna=False)
    st.markdown("<div class='sect'>Matriks kesesuaian (label proksi × prediksi)</div>", unsafe_allow_html=True)
    st.dataframe(cm, **STRETCH)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("<div class='sect'>Prediksi per musim</div>", unsafe_allow_html=True)
        st.dataframe(pd.crosstab(df["musim"], df["pred"].map(lambda k: TECH_SHORT[k])), **STRETCH)
    with c2:
        st.markdown("<div class='sect'>Prediksi per zona</div>", unsafe_allow_html=True)
        st.dataframe(pd.crosstab(df["zona"].map(ZONE_TITLE), df["pred"].map(lambda k: TECH_SHORT[k])), **STRETCH)
    st.download_button("⤓  Unduh CSV hasil batch", df.to_csv(index=False).encode("utf-8"),
                       file_name=f"batch_{arch}_thr{thr}.csv", mime="text/csv")


def render_technical() -> None:
    md(H("""<div class='neutral-box'>Tampilan ini ditujukan untuk peneliti dan penguji: unggah NetCDF, ganti
      arsitektur, atur threshold Grad-CAM, periksa detail patch, dan bandingkan kinerja model. Inferensi berjalan
      otomatis setiap kali pengaturan berubah (hasil di-cache).</div>"""))
    with st.container(border=True):
        path, key, label, arch, thr, tmp_dir = _tech_controls()

    tab_map, tab_stat, tab_eval, tab_batch = st.tabs(
        ["🗺️ Peta & Grad-CAM", "📊 Statistik & detail patch", "🏁 Evaluasi model", "🧪 Konsistensi lintas sampel"])

    with tab_eval:
        md(build_comparison_table())
        e1, e2 = st.columns([6, 5])
        with e1:
            md(card("Akurasi vs skala komputasi", img_html(cached_png("efficiency", ("eff", best_arch())), "Akurasi vs parameter")
                    + "<div class='note'>Sumbu-x logaritmik; batang galat = IK 95% Wilson. Titik merah tua = model "
                      "terpilih. Grafik ini membantu menimbang akurasi terhadap biaya komputasi.</div>",
                    kicker="Efficiency frontier"))
        with e2:
            md(build_spec_panel())

    result = None
    try:
        if path is None:
            for t in (tab_map, tab_stat):
                with t:
                    st.info("Pilih berkas sampel atau unggah berkas `.nc` untuk memulai.")
        elif not ckpt_exists(arch):
            for t in (tab_map, tab_stat):
                with t:
                    st.warning(f"Checkpoint `models/best_{arch}.pth` belum ada. Pilih arsitektur lain atau salin berkasnya.")
        else:
            with st.spinner("Menjalankan inferensi …"):
                result = run_safe(path, key, arch, thr)
            if "error" in result:
                for t in (tab_map, tab_stat):
                    with t:
                        st.error(result["error"])
                result = None
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    with tab_batch:
        if ckpt_exists(arch):
            _render_batch_section(arch, thr)
        else:
            st.warning(f"Checkpoint `models/best_{arch}.pth` belum ada.")

    if result is None:
        return
    rkey = (key, arch, thr)
    st.session_state["tech_result"] = result

    with tab_map:
        md(build_tech_kpis(result, arch))
        md(card("Peta distribusi spasial — prediksi CNN vs citra IR1",
                img_html(cached_png("tech_map", rkey, result), "Peta prediksi dan citra IR1")
                + "<div class='note'>Arsir = sisa tepi citra yang tidak membentuk patch utuh, atau patch dibuang "
                  "(mengandung NaN / BT di luar 150–340 K). Angka pada sel = confidence kelas terprediksi. "
                  "Garis 235 K = ambang klasik puncak awan konvektif dalam, sebagai acuan fisis.</div>",
                kicker="Spatial · panel A/B",
                meta=f"kisi {result['n_rows']}×{result['n_cols']} · {PS}×{PS} px · {escape(label or '')}"))
        _render_gradcam_section(result, rkey, arch, thr)

    with tab_stat:
        df = patches_dataframe(result)
        a, b = st.columns([4, 6])
        with a:
            md(build_distribution_panel(result["stats"]))
            md(build_info_panel(result, arch, thr))
        with b:
            md(build_class_table(df))
            md(build_zone_table(df))
            md(card("BT median vs confidence per patch",
                    img_html(cached_png("scatter", rkey, result, (thr,)), "Sebaran BT vs confidence")
                    + f"<div class='note'>Citra ini hanya menghasilkan {len(df)} patch; gunakan tab "
                      "<b>Konsistensi lintas sampel</b> untuk sebaran yang lebih bermakna. Garis putus = batas "
                      "label proksi (235/260/273 K); garis biru = threshold Grad-CAM.</div>",
                    kicker="Physical consistency"))
        st.markdown("<div class='sect'>Detail seluruh patch</div>", unsafe_allow_html=True)
        view = df.sort_values("confidence", ascending=False).copy()
        view["zona"] = view["zona"].map(lambda z: ZONE_TITLE.get(z, z))
        view["kelas"] = view["kelas_id"].map(lambda k: f"{k}: {LABEL_NAMES[k]}")
        view["label_proksi_BT"] = view["label_proksi_BT"].map(lambda k: f"{k}: {TECH_SHORT[k]}")
        view = view.drop(columns=["kelas_id"])
        col_cfg = None
        if hasattr(st, "column_config"):
            cc = st.column_config
            col_cfg = {
                "baris": cc.NumberColumn("Baris", format="%d"),
                "kolom": cc.NumberColumn("Kolom", format="%d"),
                "zona": cc.TextColumn("Zona"),
                "lintang": cc.NumberColumn("Lintang (°)", format="%.3f"),
                "bujur": cc.NumberColumn("Bujur (°)", format="%.3f"),
                "bt_median_K": cc.NumberColumn("BT median (K)", format="%.2f"),
                "kelas": cc.TextColumn("Kelas prediksi"),
                "confidence": cc.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.3f"),
                "label_proksi_BT": cc.TextColumn("Label proksi (BT)"),
                "sesuai_proksi": cc.CheckboxColumn("Sesuai proksi"),
                **{f"p_{k}": cc.NumberColumn(f"p({k})", format="%.3f") for k in range(4)},
            }
        st.dataframe(view, **STRETCH, hide_index=True, column_config=col_cfg)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button("⤓  Unduh CSV detail patch", df.to_csv(index=False).encode("utf-8"),
                               file_name="detail_patch.csv", mime="text/csv", **STRETCH)
        with d2:
            st.download_button("⤓  Unduh laporan teknis (.md)", tech_report(result, arch, thr).encode("utf-8"),
                               file_name="laporan_teknis_konvektif.md", mime="text/markdown", **STRETCH)


# ════════════════════════════════════════════════════════════════════════
# 14. SIDEBAR (INFO RINGKAS) & ROUTING TAMPILAN
# ════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### Tentang aplikasi")
    st.markdown(
        "Prototipe **pemantauan kondisi awan konvektif** di Jawa Barat dari arsip citra satelit "
        "Himawari-9 kanal inframerah 10,4 μm, menggunakan model *Convolutional Neural Network* "
        "(ResNet-50, VGG-16, MobileNetV2).\n\n"
        "**Bukan layanan peringatan dini resmi.** Informasi cuaca resmi: BMKG (bmkg.go.id / aplikasi Info BMKG)."
    )
    st.markdown("### Status sistem")
    ck = "\n".join(f"- {n}: {'✅ siap' if ckpt_exists(k) else '⬜ belum ada'}" for n, k in ARCH_OPTIONS.items())
    st.markdown(f"- Device: `{str(fc3.device).upper()}`\n- Streamlit: `{st.__version__}`\n{ck}")
    st.caption(ATTRIBUTION)

md(build_hero())
md(build_disclaimer())
mode = st.radio("Pilih tampilan", [MODE_PUBLIC, MODE_TECH], horizontal=True, key="mode_switch",
                label_visibility="collapsed")

if mode == MODE_PUBLIC:
    render_public()
else:
    render_technical()

md(f"<div class='foot'>{escape(ATTRIBUTION)} · Data: {escape(SENSOR_TAG)} (arsip) · "
   "Sistem pemantauan informatif untuk edukasi & riset — bukan peringatan dini resmi BMKG.</div>")