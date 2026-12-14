# app.py
# ════════════════════════════════════════════════════════════════════════
# FC4 — Dashboard Pemantauan Kondisi Awan Jawa Barat
# Citra Himawari-9 AHI kanal 13 (IR1, 10,4 μm) · Klasifikasi CNN (transfer learning)
#
# Dua tampilan:
#   1. Pemantauan Masyarakat (default) — bahasa awam, auto-load data sampel,
#      pemilih kabupaten/kota (jendela geser 32×32 berpusat di kota, radius ±89 km),
#      banner data arsip, kartu kota (kategori + suhu °C), peta per kota, unduh ringkasan.
#      Detail teknis (Kelvin, keyakinan, koordinat) ada di expander "Lihat Detail Teknis".
#   2. Eksplorasi Teknis (Peneliti/Penguji) — kisi tetap (protokol evaluasi baku),
#      unggah NetCDF, pilih arsitektur, threshold & Grad-CAM, detail patch, evaluasi model
#      multi-seed dari models/hasil_evaluasi.json (keluaran notebook Tahap 1).
#
# app.py memanggil fc3.load_model, fc3.build_cam_engine, fc3.run_inference,
# fc3.run_city_inference, fc3.get_best_arch, fc3.get_region, fc3.PatchDatasetInfer,
# fc3.KOTA, dan konstanta fc3.*.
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

# Palet kategori mengikuti bahasa warna peta suhu (kuning = hangat → biru tua = sangat dingin), dengan
# kecerahan menurun monoton (L* ≈ 78 / 67 / 50 / 22) agar tetap terurut bagi pembaca buta warna.
# Sengaja TIDAK memakai urutan kuning–oranye–merah yang menyerupai tingkat peringatan BMKG.
# Warna tidak pernah menjadi satu-satunya pembawa makna: selalu disertai ikon dan teks label.
CLASS_COLORS = {0: "#D8C14A", 1: "#4FB39A", 2: "#2B7BBA", 3: "#22306E"}
CLASS_ICON = {0: "☀️", 1: "🌥️", 2: "☁️", 3: "🌧️"}

# Nama kelas untuk masyarakat umum (informatif, bukan status bahaya/siaga).
PUBLIC_NAMES = {
    0: "Cerah hingga Berawan Rendah",
    1: "Berawan Menengah",
    2: "Awan Mulai Menjulang",
    3: "Awan Puncak Sangat Dingin (Potensi Hujan Lebat)",
}
PUBLIC_SHORT = {0: "Cerah / Berawan Rendah", 1: "Berawan Menengah",
                2: "Mulai Menjulang", 3: "Puncak Sangat Dingin"}
# Satu kalimat untuk kartu utama kota (penjelasan panjang ada di expander).
CLASS_BRIEF = {
    0: "Puncak awan hangat: langit cerah atau hanya berawan rendah.",
    1: "Awan lapisan menengah; belum tampak awan yang tumbuh tinggi.",
    2: "Ada awan yang tumbuh cukup tinggi; puncaknya sudah dingin.",
    3: "Puncak awan sangat dingin dan tinggi; kawasan ini berpotensi mengalami hujan lebat.",
}
TECH_SHORT = {0: "Low / Clear", 1: "Mid-level", 2: "Mod. Conv", 3: "Deep Conv"}
CLASS_RANGE_C = {0: "di atas ±0 °C", 1: "±0 hingga −13 °C", 2: "−13 hingga −38 °C", 3: "di bawah −38 °C"}
CLASS_RANGE_K = {0: "BT ≥ 273 K", 1: "260 ≤ BT < 273 K", 2: "235 ≤ BT < 260 K", 3: "BT < 235 K"}
CLASS_DESC = {
    0: "Puncak awan relatif hangat. Langit cerah atau hanya tertutup awan rendah; "
       "ciri awan konvektif tidak tampak pada citra satelit.",
    1: "Awan lapisan menengah. Belum menunjukkan ciri awan konvektif yang tumbuh menjulang.",
    2: "Awan yang mulai tumbuh menjulang; puncaknya sudah cukup dingin (−13 hingga −38 °C). Awan jenis ini "
       "dapat berkembang menjadi awan hujan.",
    3: "Puncak awan sangat dingin (di bawah −38 °C), menandakan awan yang tumbuh sangat tinggi. "
       "Kawasan dengan kategori ini berpotensi mengalami hujan lebat, kadang disertai petir dan angin "
       "kencang. Karena satu kotak analisis selebar ±178 km, kategori ini menggambarkan kondisi sekumpulan "
       "awan di kawasan tersebut, bukan satu awan tertentu.",
}
# Panduan awam per kategori (tanpa Kelvin): dipakai di kartu kota dan expander "Pelajari Arti 4 Kategori Awan".
CLASS_SKY = {
    0: "Langit cerah, berawan tipis, atau hanya ada awan rendah.",
    1: "Langit berawan atau mendung oleh lapisan awan di ketinggian menengah.",
    2: "Ada awan yang tumbuh tinggi dan bergumpal seperti kembang kol.",
    3: "Awan sangat tinggi dan tebal; bagian atasnya sering melebar seperti landasan.",
}
CLASS_WEATHER = {
    0: "Umumnya tidak hujan; kalaupun ada, biasanya gerimis atau hujan ringan.",
    1: "Mungkin ada hujan ringan, tetapi belum tampak awan yang tumbuh tinggi.",
    2: "Mungkin ada hujan sedang hingga lebat di sebagian tempat. Awan seperti ini bisa terus tumbuh, "
       "bisa juga melemah.",
    3: "Mungkin ada hujan lebat, petir, dan angin kencang di sebagian kawasan, tetapi tidak di semua tempat.",
}
CLASS_REMEMBER = {
    0: "“Cerah” pada citra satelit tidak selalu berarti langit bersih sama sekali.",
    1: "Kategori ini juga bisa muncul dari campuran awan rendah dan awan tinggi dalam kawasan yang sama.",
    2: "Kategori ini menggambarkan awan yang sedang tumbuh, bukan status siaga.",
    3: "“Potensi” berarti mungkin, bukan pasti. Sebagian puncak dingin bisa berupa awan tipis yang tinggi "
       "dan tidak menurunkan hujan.",
}
# Warna latar peta yang khas untuk tiap kategori (diambil dari palet BT_CMAP = YlGnBu_r).
MAP_SWATCH = {0: "#E1F3B2", 1: "#85CFBA", 2: "#3AAEC3", 3: "#2350A1"}

# Batas BT median label proksi (identik dengan Tabel pelabelan di naskah Bab III).
PROXY_EDGES_K = (235.0, 260.0, 273.0)

ZONE_ORDER = ("jabar_barat", "jabar_timur")
ZONE_TITLE = {"jabar_barat": "Zona Barat", "jabar_timur": "Zona Timur"}


ARCH_OPTIONS = {"ResNet-50": "resnet50", "VGG-16": "vgg16", "MobileNetV2": "mobilenet_v2"}
ARCH_DISPLAY = {v: k for k, v in ARCH_OPTIONS.items()}

# Metrik LAMA (satu run, split per timestamp) — hanya dipakai bila models/hasil_evaluasi.json
# (rerata ± SD lima seed, split per hari, keluaran notebook Tahap 1) belum disalin.
EVAL_FILE = MODEL_DIR / "hasil_evaluasi.json"
PARAMS_M = {"resnet50": 23.52, "vgg16": 134.28, "mobilenet_v2": 2.23}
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
ISO_PUBLIC = "#C026D3"                      # isoterm −38 °C pada peta publik (magenta: kontras di kuning & biru)
DEFAULT_CITY = "Bandung"
# Kota yang diberi label nama di peta (sisanya hanya titik, agar label tidak bertumpuk).
# Posisi label per kota: (geser bujur, geser lintang, ha, va). Kota tanpa entri memakai kanan-atas;
# Cimahi tidak diberi label kecuali dipilih karena berimpit dengan Bandung.
LABEL_POS = {"Jakarta": (-0.07, 0.035, "right", "bottom"), "Depok": (-0.07, 0.0, "right", "center"),
             "Bogor": (0.07, 0.0, "left", "center"), "Cianjur": (-0.07, 0.035, "right", "bottom"),
             "Sukabumi": (-0.07, 0.035, "right", "bottom"), "Purwakarta": (-0.07, 0.035, "right", "bottom"),
             "Garut": (-0.07, 0.035, "right", "bottom"), "Tasikmalaya": (-0.07, -0.045, "right", "top"),
             "Ciamis": (0.0, 0.075, "center", "bottom"), "Banjar": (0.07, -0.045, "left", "top"),
             "Sumedang": (0.07, -0.045, "left", "top"), "Majalengka": (0.07, 0.035, "left", "bottom")}
CITY_NO_LABEL = {"Cimahi"}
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
.st-key-mode_switch [role="radiogroup"] { gap: 6px; flex-wrap: wrap; }
.st-key-mode_switch [role="radiogroup"] > label, .st-key-mode_switch [role="radiogroup"] > div {
  border: 1px solid var(--line2); border-radius: 10px; padding: 4px 10px; margin: 0; background: #fff;
}
.st-key-mode_switch [role="radiogroup"] label p { font-size: .82rem !important; font-weight: 600; }
.st-key-mode_switch [data-testid="stWidgetLabel"] p { font-size: .78rem !important; color: var(--ink3); }
.st-key-mode_switch [role="radiogroup"] > label:has(input:checked),
.st-key-mode_switch [role="radiogroup"] > div:has(input:checked) {
  border-color: var(--brand); background: var(--brand-soft);
}

/* Hero */
.hero { display: flex; justify-content: space-between; gap: 20px; flex-wrap: wrap; align-items: flex-end;
        padding: 0 0 6px; margin-bottom: 4px; }
.hero-kicker { font-size: .78rem; letter-spacing: .1em; text-transform: uppercase; color: var(--brand); font-weight: 800; }
.hero-title { font-size: 1.75rem; font-weight: 800; letter-spacing: -.02em; line-height: 1.15; margin: 6px 0 6px; color: var(--ink); }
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

/* Banner data arsip (menonjol, bukan alarm) */
.archive-banner { display: flex; gap: 14px; align-items: flex-start; background: #FFF7E6; border: 2px solid #F59E0B;
                  border-left: 10px solid #D97706; border-radius: 14px; padding: 16px 20px; margin: 8px 0 18px; }
.archive-banner .ab-icon { font-size: 1.9rem; line-height: 1; }
.archive-banner .ab-main { font-size: 1.2rem; font-weight: 800; color: #7C2D12; line-height: 1.45; }
.archive-banner .ab-sub { font-size: .95rem; color: #9A3412; margin-top: 6px; line-height: 1.55; }

/* Kartu kota gaya aplikasi cuaca */
.wx { position: relative; border-radius: 20px; padding: 22px 26px 18px; margin: 4px 0 18px;
      background: linear-gradient(135deg, var(--bg) 0%, #FFFFFF 72%); border: 1px solid var(--line);
      border-left: 10px solid var(--c); box-shadow: 0 1px 2px rgba(15,23,42,.05), 0 12px 30px -22px rgba(15,23,42,.35); }
.wx-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }
.wx .city-name { font-size: 2rem; line-height: 1.1; }
.wx-sub { color: var(--ink3); font-size: .92rem; margin-top: 4px; }
.wx-icon { font-size: 4.2rem; line-height: 1; }
.wx-main { display: flex; align-items: flex-end; gap: 16px; flex-wrap: wrap; margin-top: 10px; }
.wx-temp { font-size: 3.8rem; font-weight: 800; letter-spacing: -.03em; line-height: .95; color: var(--ink);
           font-variant-numeric: tabular-nums; }
.wx-tl { font-size: .98rem; color: var(--ink2); padding-bottom: 6px; line-height: 1.45; }
.wx-tl b { color: var(--ink); }
.wx-tlabel { display: inline-block; font-weight: 800; color: var(--ink); background: #EEF2FF; border: 1px solid #C7D2FE;
             border-radius: 8px; padding: 2px 9px; margin-bottom: 4px; font-size: .95rem; }
.wx-notair { display: block; margin-top: 4px; font-size: .86rem; color: #9A3412; font-weight: 600; }
.wx-cat { display: flex; align-items: center; gap: 10px; margin-top: 16px; font-size: 1.4rem; font-weight: 800; color: var(--ink); }
.wx-cat i { display: inline-block; width: 16px; height: 16px; border-radius: 4px; background: var(--c); flex: none; }
.wx-desc { font-size: 1.05rem; color: var(--ink2); margin-top: 4px; line-height: 1.55; }
.wx-meta { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
.wx-meta span { background: rgba(255,255,255,.8); border: 1px solid var(--line); border-radius: 10px; padding: 6px 12px;
                font-size: .9rem; color: var(--ink2); }
.wx-meta b { color: var(--ink); }
.wx-note { font-size: .9rem; color: var(--ink3); margin-top: 12px; line-height: 1.55; }
.legend-row { display: flex; flex-wrap: wrap; gap: 8px 16px; font-size: .92rem; color: var(--ink2); margin: 2px 0 8px; }
.legend-row b { color: var(--ink); }
.st-key-public_city_pills [data-testid="stWidgetLabel"] p { font-size: 1rem !important; }
.st-key-public_city_pills button p { font-size: .95rem; }
@media (max-width: 640px) {
  .hero-sub, .hero-kicker { display: none; }
  .archive-banner { padding: 10px 12px; gap: 10px; border-left-width: 6px; }
  .archive-banner .ab-icon { font-size: 1.3rem; }
  .archive-banner .ab-main { font-size: .98rem; }
  .archive-banner .ab-sub { font-size: .85rem; }
  .legend-row { font-size: .85rem; gap: 4px 12px; }
  .wx { padding: 16px 16px 14px; }
  .wx .city-name { font-size: 1.6rem; }
  .wx-icon { font-size: 2.8rem; }
  .wx-temp { font-size: 3rem; }
}

/* Kartu kota & daftar kota */
.city-name { font-size: 1.6rem; font-weight: 800; color: var(--ink); letter-spacing: -.01em; }
.pillrow { margin: 4px 0 12px; }
.pillrow .ph { font-weight: 700; font-size: .92rem; color: var(--ink2); margin-bottom: 6px; display: flex; align-items: center; gap: 8px; }
.pill { display: inline-block; padding: 4px 11px; border-radius: 999px; border: 1px solid var(--line2); background: #fff;
        margin: 3px 6px 3px 0; font-size: .9rem; color: var(--ink); }
.pill.sel { border: 2px solid var(--ink); font-weight: 800; }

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
.lg .row { font-size: .88rem; color: var(--ink2); line-height: 1.5; margin-top: 7px; }
.lg .row b { color: var(--ink); }
.swd, .swb { display: inline-block; width: 12px; height: 12px; vertical-align: -1px; margin: 0 4px 0 2px; }
.swd { border-radius: 50%; border: 1.5px solid var(--ink); }
.swb { border-radius: 3px; border: 1px solid var(--line2); }
.scale { margin: 14px 0 18px; }
.scale-ends { display: flex; justify-content: space-between; gap: 12px; font-size: .8rem; color: var(--ink3); margin-bottom: 5px; }
.scale-bar { position: relative; height: 16px; border-radius: 8px; border: 1px solid var(--line2); }
.scale-bar i { position: absolute; top: -5px; bottom: -5px; width: 2px; margin-left: -1px; background: var(--ink); }
.scale-ticks { position: relative; height: 20px; font-size: .8rem; font-weight: 700; color: var(--ink2); margin-top: 4px; }
.scale-ticks span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
.scale-seg { display: grid; text-align: center; font-size: 1.35rem; margin-top: 2px; }
.myth { margin-top: 16px; border: 1px solid var(--line); border-radius: 12px; padding: 12px 16px; background: var(--soft); }
.myth-t { font-weight: 800; color: var(--ink); margin-bottom: 4px; }
.myth ol { margin: 0; padding-left: 1.2rem; }
.myth li { font-size: .9rem; color: var(--ink2); line-height: 1.55; margin: 4px 0; }
.wx-weather { font-size: .98rem; color: var(--ink2); margin-top: 8px; line-height: 1.5; }
.wx-weather b { color: var(--ink); }
.wx-flag { font-size: .92rem; color: var(--ink2); margin-top: 10px; line-height: 1.5; padding: 8px 12px;
  background: var(--soft); border: 1px solid var(--line); border-radius: 10px; }
.wx-flag b { color: var(--ink); }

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
.dtable td:first-child { white-space: nowrap; }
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
def load_basemap(bbox: tuple | None = None) -> list:
    """Garis pantai & batas provinsi (Natural Earth via Cartopy) — OPSIONAL.

    `bbox` = (bujur_barat, bujur_timur, lintang_selatan, lintang_utara); default
    domain kisi analisis. Bila cartopy/shapely tidak terpasang atau unduhan gagal,
    peta tetap tampil tanpa garis pantai. Nonaktifkan dengan env KONVEKTIF_BASEMAP=0.
    """
    if os.environ.get("KONVEKTIF_BASEMAP", "1") == "0":
        return []
    try:
        import cartopy.io.shapereader as shpreader
        from shapely.geometry import box
    except Exception:  # noqa: BLE001
        return []
    x0, x1, y0, y1 = bbox or (fc3.LON_MIN, fc3.LON_MAX, fc3.LAT_MIN, fc3.LAT_MAX)
    bb = box(x0 - 0.6, y0 - 0.6, x1 + 0.6, y1 + 0.6)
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


@st.cache_data(show_spinner=False, ttl=300)
def load_eval(path: str, signature: int) -> dict | None:
    """Ringkasan evaluasi multi-seed dari notebook Tahap 1 (models/hasil_evaluasi.json)."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    return d if isinstance(d, dict) and d.get("model") else None


def eval_signature() -> int:
    return int(EVAL_FILE.stat().st_mtime) if EVAL_FILE.exists() else 0


def current_eval() -> dict | None:
    return load_eval(str(EVAL_FILE), eval_signature())


def test_n() -> int:
    ev = current_eval()
    return int(ev["n_uji"]) if ev and ev.get("n_uji") else TEST_N


@st.cache_data(show_spinner=False, max_entries=32)
def _city_cached(_path: str, key: tuple, arch: str) -> dict:
    model, _ = load_bundle(arch, str(MODEL_DIR))
    with _infer_lock():
        return fc3.run_city_inference(_path, model)


def run_city_safe(path: str, key: tuple, arch: str) -> dict:
    """Inferensi jendela kota ter-cache; galat dikembalikan sebagai dict."""
    try:
        return _city_cached(path, key, arch)
    except FileNotFoundError as e:
        return {"error": f"Berkas model/data tidak ditemukan. {e}", "kind": "missing"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"Inferensi gagal — {type(e).__name__}: {e}", "kind": "runtime"}


def temp_phrase(bt_k: float) -> str:
    """Penjelasan singkat suhu puncak awan (ambang sama dengan pelabelan)."""
    return {3: "Sangat dingin: puncak awan sangat tinggi.",
            2: "Dingin: ada awan yang tumbuh cukup tinggi.",
            1: "Sejuk: awan lapisan menengah.",
            0: "Hangat: langit cerah atau hanya awan rendah."}[proxy_label(bt_k)]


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
    """Judul panel di kiri; keterangan di baris kedua sehingga tidak pernah bertumpuk."""
    ax.set_title(left, loc="left", color=TXT_HI, fontsize=13, fontweight=700, pad=24 if right else 10)
    if right:
        ax.text(0.0, 1.015, right, transform=ax.transAxes, ha="left", va="bottom", color=TXT_DIM, fontsize=10)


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


def _text_on(hex_color: str) -> str:
    """Warna teks (gelap/terang) yang terbaca di atas warna isi."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    lum = 0.2126 * r ** 2.2 + 0.7152 * g ** 2.2 + 0.0722 * b ** 2.2
    return TXT_HI if lum > 0.28 else "#FFFFFF"


# ════════════════════════════════════════════════════════════════════════
# 8. FIGURE — TAMPILAN PUBLIK
# ════════════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════════════
# 9. FIGURE — TAMPILAN TEKNIS
# ════════════════════════════════════════════════════════════════════════
def make_city_map(cres, selected: str) -> Figure:
    """Peta kondisi awan per kota: citra suhu puncak awan (°C, abu-abu seperti citra
    satelit inframerah), titik kota berwarna kategori, dan kotak analisis kota terpilih."""
    bt = np.asarray(cres["bt_region"], dtype=float)
    lat, lon = np.asarray(cres["lat_region"], dtype=float), np.asarray(cres["lon_region"], dtype=float)
    x0, x1 = _edges(lon, bt.shape[1])
    y0, y1 = _edges(lat, bt.shape[0])
    origin = "upper" if lat[0] > lat[-1] else "lower"
    sel = next((w for w in cres["windows"] if w["name"] == selected), None)
    # Tampilan diperbesar ke sekitar kota-kota + kotak analisis kota terpilih (bukan seluruh area baca).
    lons, lats = [w["lon"] for w in cres["windows"]], [w["lat"] for w in cres["windows"]]
    vx0, vx1 = min(lons) - 0.4, max(lons) + 0.4
    vy0, vy1 = min(lats) - 0.35, max(lats) + 0.35
    if sel is not None and sel.get("win_lon"):
        vx0, vx1 = min(vx0, sel["win_lon"][0] - 0.05), max(vx1, sel["win_lon"][1] + 0.05)
        vy0, vy1 = min(vy0, sel["win_lat"][0] - 0.05), max(vy1, sel["win_lat"][1] + 0.05)
    vx0, vx1, vy0, vy1 = max(vx0, x0), min(vx1, x1), max(vy0, y0), min(vy1, y1)
    aspect = (vy1 - vy0) / max(vx1 - vx0, 1e-9)
    ax_w = 8.4
    ax_h = ax_w * aspect
    fig_h = ax_h + 3.0
    fig = Figure(figsize=(10.0, fig_h), facecolor=FIG_BG)
    ax = fig.add_axes([0.09, 2.2 / fig_h, ax_w / 10.0, ax_h / fig_h])
    _geo_axes(ax, lon_step=0.5, lat_step=0.5)
    bt_c = bt - 273.15
    # Palet sama dengan panel B Mode Teknis: kuning pucat = hangat (cerah/awan rendah), biru tua = dingin (awan tinggi).
    # Dipilih agar "makin pekat = makin tinggi awannya" sesuai intuisi awam (skala abu-abu IR terasa terbalik).
    cmap = mpl.colormaps[BT_CMAP].with_extremes(bad=NODATA_BG)
    im = ax.imshow(np.ma.masked_invalid(bt_c), cmap=cmap, vmin=BT_VMIN - 273.15, vmax=BT_VMAX - 273.15,
                   origin=origin, extent=[x0, x1, y0, y1], interpolation="nearest", zorder=1)
    has_iso = _iso_contour(ax, lon, lat, bt_c, level=ISO_K - 273.15, lw=1.4, color=ISO_PUBLIC)
    _draw_basemap(ax, load_basemap((round(vx0, 1), round(vx1, 1), round(vy0, 1), round(vy1, 1))))

    if sel is not None and sel.get("win_lon"):
        (wx0, wx1), (wy0, wy1) = sel["win_lon"], sel["win_lat"]
        col = CLASS_COLORS[sel["pred"]] if sel["valid"] else "#64748B"
        for lw, c in ((7.5, "white"), (5.0, TXT_HI), (2.6, col)):
            ax.add_patch(Rectangle((wx0, wy0), wx1 - wx0, wy1 - wy0, fill=False, edgecolor=c, lw=lw, zorder=8))
    for w in cres["windows"]:
        is_sel = w["name"] == selected
        col = CLASS_COLORS[w["pred"]] if w["valid"] else "#94A3B8"
        ms = 15 if is_sel else 10.5
        # cincin putih di bawah titik: tetap terlihat di latar gelap (biru tua) maupun terang (kuning)
        ax.plot(w["lon"], w["lat"], marker="o", ms=ms + 5, mfc="white", mec="white", zorder=9.5 if is_sel else 8.5)
        ax.plot(w["lon"], w["lat"], marker="o" if w["valid"] else "X", ms=ms, mfc=col,
                mec=TXT_HI, mew=2.4 if is_sel else 1.3, zorder=10 if is_sel else 9)
        if is_sel or w["name"] not in CITY_NO_LABEL:
            dx, dy, ha, va = LABEL_POS.get(w["name"], (0.07, 0.035, "left", "bottom"))
            t = ax.text(w["lon"] + dx, w["lat"] + dy, w["name"], fontsize=11.5 if is_sel else 9.5,
                        fontweight=800 if is_sel else 600, color=TXT_HI, ha=ha, va=va, zorder=11)
            _halo(t, 3.4)
    ax.set_xlim(vx0, vx1)
    ax.set_ylim(vy0, vy1)
    _titles(ax, "Kondisi awan per kota · data arsip", wib_text(cres.get("dt_obj")))

    cax = fig.add_axes([0.2, 1.42 / fig_h, 0.6, 0.17 / fig_h])
    cb = _cbar(fig, im, cax, "Suhu puncak awan (°C): kuning pucat = hangat (cerah/awan rendah) · "
               "biru tua = dingin (awan tinggi)", orientation="horizontal", extend="both")
    if has_iso:
        cb.ax.axvline(ISO_K - 273.15, color=ISO_PUBLIC, lw=1.8)
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: dec(v, 0)))
    r_km = cres.get("radius_km", PS / 2 * 0.05 * 111)
    handles = [Line2D([], [], marker="o", ls="none", mfc=CLASS_COLORS[k], mec=TXT_HI, mew=1.2, ms=11,
                      label=PUBLIC_NAMES[k]) for k in range(4)]
    handles.append(Patch(facecolor="none", edgecolor=TXT_HI, lw=2.2,
                         label=f"Kawasan analisis {selected} (±{dec(2 * r_km, 0)} × {dec(2 * r_km, 0)} km)"))
    if any(not w["valid"] for w in cres["windows"]):
        handles.append(Line2D([], [], marker="X", ls="none", mfc="#94A3B8", mec=TXT_HI, ms=10, label="Data tidak valid"))
    if has_iso:
        handles.append(Line2D([], [], color=ISO_PUBLIC, lw=1.8, label="Batas −38 °C (puncak sangat dingin)"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
               fontsize=10.5, labelcolor=TXT, handlelength=1.6, columnspacing=1.8)
    return fig


def make_tech_map(result) -> Figure:
    """A (atas): prediksi 4 kelas per patch; B (bawah): BT IR1 (K) + isoterm 235 K.

    Panel ditumpuk vertikal dan keterangan judul berada di baris kedua, sehingga
    judul panel A dan B tidak bertumpuk pada lebar layar berapa pun.
    """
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
    fig_w, ax_w = 10.0, 8.2
    ax_h = ax_w * aspect
    top, gap, bottom = 0.8, 1.15, 1.45
    fig_h = top + ax_h + gap + ax_h + bottom
    left = 0.95 / fig_w
    fig = Figure(figsize=(fig_w, fig_h), facecolor=FIG_BG)
    ax1 = fig.add_axes([left, (bottom + ax_h + gap) / fig_h, ax_w / fig_w, ax_h / fig_h])
    ax2 = fig.add_axes([left, bottom / fig_h, ax_w / fig_w, ax_h / fig_h])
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
                    y = (py1 - (ri + 0.5) * ch) if origin == "upper" else (py0 + (ri + 0.5) * ch)
                    t = ax1.text(x, y, f"{TECH_SHORT[k]}\n{dec(float(proba_map[ri, ci].max()), 3)}",
                                 ha="center", va="center", fontsize=11, fontweight=700,
                                 color=_text_on(CLASS_COLORS[k]), zorder=7, linespacing=1.3)
                    _halo(t, 3.0, color=CLASS_COLORS[k])
    _iso_contour(ax1, lon, lat, bt, lw=1.1, ls="dashed")
    _tag(ax1, 0.012, 0.965,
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
        _tag(ax2, 0.012, 0.965, f"BT min  {dec(float(finite.min()))} K\nBT maks {dec(float(finite.max()))} K\n"
                                f"BT<235 K {dec(frac)}% piksel")
    else:
        _tag(ax2, 0.012, 0.965, "Tidak ada piksel valid")
    if not has_iso:
        _tag(ax2, 0.988, 0.035, "tidak ada piksel BT < 235 K", ha="right", va="bottom", size=9)
    cax = ax2.inset_axes([1.02, 0.0, 0.025, 1.0])
    cb = _cbar(fig, im, cax, "Brightness Temperature IR1 (K)", extend="both")
    cb.ax.axhline(ISO_K, color=ISO_C, lw=1.4)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    _titles(ax2, "B   Brightness Temperature IR1", "Band 13 · 10,4 μm")
    for ax in (ax1, ax2):
        ax.set_xlim(lon_lo, lon_hi)
        ax.set_ylim(lat_lo, lat_hi)

    handles = [Patch(facecolor=CLASS_COLORS[k], edgecolor="none", label=f"{k}: {LABEL_NAMES[k]}") for k in range(4)]
    handles.append(Patch(facecolor=NODATA_BG, edgecolor=NODATA_HATCH, hatch="////", label="Tanpa data / dibuang / sisa tepi"))
    handles.append(Line2D([], [], color=ISO_C, lw=1.5, label="Isoterm 235 K"))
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
    """Akurasi data uji vs jumlah parameter (log). Multi-seed: rerata ± SD; lama: IK 95% Wilson."""
    best = best_arch() or "resnet50"
    ev = current_eval()
    fig = Figure(figsize=(7.4, 4.4), facecolor=FIG_BG)
    ax = fig.add_subplot(111)
    _style_axes(ax)
    ax.set_xscale("log")
    accs = []
    for key, name in ARCH_DISPLAY.items():
        x = PARAMS_M[key]
        if ev is not None:
            if key not in ev["model"]:
                continue
            y = ev["model"][key]["metrik_rerata"]["akurasi"]
            sd = ev["model"][key]["metrik_sd"].get("akurasi") or 0.0
            lo, hi = y - sd, y + sd
            f1 = ev["model"][key]["metrik_rerata"].get("f1_makro")
        else:
            sp = MODEL_SPECS[key]
            y, f1 = sp["accuracy"], sp["f1"]
            lo, hi = (v * 100 for v in wilson_ci(y / 100, TEST_N))
        is_best = key == best
        col = CLASS_COLORS[3] if is_best else CLASS_COLORS[0]
        accs += [lo, hi]
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=col, elinewidth=1.4, capsize=5, zorder=3)
        ax.scatter([x], [y], s=120, color=col, edgecolors="white", linewidths=1.5, zorder=4)
        f1_txt = f" · F1 makro {dec(f1, 1)}%" if f1 is not None else ""
        left = key == "resnet50"
        t = ax.annotate(f"{name}{' (terpilih)' if is_best else ''}\nakurasi {dec(y, 1)}%{f1_txt}", (x, y),
                        xytext=(-12 if left else 12, -6), textcoords="offset points", fontsize=9.5,
                        color=TXT_HI, fontweight=700 if is_best else 500, va="top",
                        ha="right" if left else "left", zorder=5)
        _halo(t, 3)
    if accs:
        ax.set_ylim(min(accs) - 3, min(100.5, max(accs) + 3))
    ax.set_xlim(1.2, 500)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} jt"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Jumlah parameter (juta, skala log)", fontsize=10)
    ax.set_ylabel(f"Akurasi data uji (n = {test_n()})" + (" · rerata ± SD" if ev else " ± IK 95%"), fontsize=10)
    fig.tight_layout()
    return fig


def make_cm_figure() -> Figure:
    """Confusion matrix data uji, dijumlahkan atas semua seed (persen per baris)."""
    ev = current_eval()
    archs = [a for a in ARCH_DISPLAY if ev and a in ev["model"]]
    best = best_arch()
    fig = Figure(figsize=(3.9 * max(len(archs), 1) + 0.8, 4.4), facecolor=FIG_BG, layout="constrained")
    axs = fig.subplots(1, max(len(archs), 1), squeeze=False)[0]
    for j, (ax, a) in enumerate(zip(axs, archs)):
        cm = np.asarray(ev["model"][a]["confusion_matrix_jumlah_5_seed"], dtype=float)
        rs = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm, rs, out=np.zeros_like(cm), where=rs > 0) * 100
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(4):
            for k in range(4):
                ax.text(k, i, f"{dec(pct[i, k], 0)}%\n({int(cm[i, k])})", ha="center", va="center", fontsize=8.5,
                        color="white" if pct[i, k] > 60 else TXT_HI)
        ax.set_xticks(range(4), [TECH_SHORT[k] for k in range(4)], rotation=30, ha="right", fontsize=8.5)
        ax.set_yticks(range(4), [TECH_SHORT[k] for k in range(4)] if j == 0 else [], fontsize=8.5)
        ax.set_xlabel("Prediksi", fontsize=9.5)
        _titles(ax, ARCH_DISPLAY[a], "model terpilih" if a == best else "pembanding")
    axs[0].set_ylabel("Label proksi (BT median)", fontsize=9.5)
    return fig


@st.cache_data(show_spinner=False, max_entries=96)
def cached_png(kind: str, rkey: tuple, _result: dict | None = None, extra: tuple = ()) -> bytes:
    """Render figure sekali per (jenis, hasil, parameter) — menu berpindah tanpa render ulang."""
    if kind == "city_map":
        (selected,) = extra
        fig = make_city_map(_result, selected)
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
    elif kind == "cm":
        fig = make_cm_figure()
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
        <div class='hero-sub'>Kondisi awan di sekitar kota-kota Jawa Barat dari arsip citra satelit, dibantu kecerdasan buatan.</div>
      </div>
    </div>""")


def build_disclaimer() -> str:
    return H("""
    <div class='info-box'>
      ℹ️ <b>Ini sistem pemantauan informatif, bukan peringatan dini resmi.</b>
      Aplikasi ini adalah prototipe penelitian yang membaca <b>arsip</b> citra satelit (bukan data langsung/real-time)
      untuk keperluan edukasi dan riset. Untuk prakiraan dan peringatan cuaca resmi, rujuk BMKG melalui
      <b>bmkg.go.id</b> atau aplikasi <b>Info BMKG</b>.
    </div>""")


def build_class_legend() -> str:
    """Isi expander 'Pelajari Arti 4 Kategori Awan' untuk masyarakat awam (tanpa satuan Kelvin)."""
    r_km = dec(PS / 2 * 0.05 * 111, 0)
    span = BT_VMAX - BT_VMIN
    pos = {t: (BT_VMAX - t) / span * 100 for t in (273.15, 260.0, 235.0)}
    seg = [(BT_VMAX - 273.15), (273.15 - 260.0), (260.0 - 235.0), (235.0 - BT_VMIN)]
    stops = ", ".join(f"{c} {p}%" for c, p in zip(
        ["#ffffd9", "#f1faba", "#d6efb3", "#abdeb7", "#73c8bd", "#42b6c4", "#2498c1", "#2072b1", "#234da0",
         "#1f2f87", "#081d58"], range(0, 101, 10)))
    ticks = "".join(f"<span style='left:{pos[t]:.1f}%'>{lab}</span>"
                    for t, lab in ((273.15, "0 °C"), (260.0, "−13 °C"), (235.0, "−38 °C")))
    marks = "".join(f"<i style='left:{pos[t]:.1f}%'></i>" for t in pos)
    segs = "".join(f"<div title='{escape(PUBLIC_NAMES[k])}'>{CLASS_ICON[k]}</div>" for k in range(4))
    scale = (f"<div class='scale'><div class='scale-ends'><span>← lebih hangat (awan rendah)</span>"
             f"<span>lebih dingin (awan lebih tinggi) →</span></div>"
             f"<div class='scale-bar' style='background:linear-gradient(90deg, {stops});'>{marks}</div>"
             f"<div class='scale-ticks'>{ticks}</div>"
             f"<div class='scale-seg' style='grid-template-columns:{seg[0]:.1f}fr {seg[1]:.1f}fr {seg[2]:.1f}fr {seg[3]:.1f}fr;'>"
             f"{segs}</div></div>")
    items = []
    for k in range(4):
        items.append(
            f"<div class='lg' style='--c:{CLASS_COLORS[k]};'><div class='i'>{CLASS_ICON[k]}</div>"
            f"<div class='t'>{escape(PUBLIC_NAMES[k])}</div>"
            f"<div class='r'>Suhu puncak awan {CLASS_RANGE_C[k]}</div>"
            f"<div class='row'><b>Di langit:</b> {escape(CLASS_SKY[k])}</div>"
            f"<div class='row'><b>Cuaca yang mungkin terjadi:</b> {escape(CLASS_WEATHER[k])}</div>"
            f"<div class='row'><b>Perlu diingat:</b> {escape(CLASS_REMEMBER[k])}</div>"
            f"<div class='row'><b>Di peta:</b> <span class='swd' style='background:{CLASS_COLORS[k]};'></span>titik kota"
            f" · <span class='swb' style='background:{MAP_SWATCH[k]};'></span>warna latar di sekitarnya</div></div>")
    salah = (
        "<div class='myth'><div class='myth-t'>Tiga hal yang sering disalahpahami</div><ol>"
        "<li><b>Ini data arsip, bukan kondisi sekarang.</b> Tanggal dan jam pengamatan tertulis di kotak oranye "
        "di bagian atas.</li>"
        f"<li><b>Kategori berlaku untuk kawasan radius ±{r_km} km,</b> bukan tepat di titik kota. Di dalam kawasan "
        "yang sama, sebagian tempat bisa hujan dan sebagian lain tidak.</li>"
        "<li><b>Kategori bukan status siaga atau peringatan.</b> Untuk peringatan cuaca resmi, buka bmkg.go.id "
        "atau aplikasi Info BMKG.</li></ol></div>")
    return H("<div class='note' style='margin-top:0'>Satelit tidak memotret hujan. Satelit mengukur <b>suhu di "
             "puncak awan</b>: makin tinggi awan tumbuh, makin dingin puncaknya. Dashboard ini mengelompokkan suhu "
             "tersebut menjadi empat kategori.</div>"
             f"{scale}<div class='legend-grid'>{''.join(items)}</div>"
             "<div class='note'><b>Titik kota dan warna latar peta memakai urutan warna yang sama:</b> kuning = "
             "hangat (cerah atau awan rendah), hijau kebiruan dan biru = makin dingin, biru tua = sangat dingin. "
             "Titik kota menunjukkan kategori seluruh kawasan; warna latar menunjukkan suhu di setiap tempat.</div>"
             f"{salah}")


def build_archive_banner(dt_obj, sample=None) -> str:
    """Banner menonjol: data arsip, bukan kondisi saat ini, bukan peringatan dini BMKG."""
    when = wib_text(dt_obj, with_day=False) if dt_obj else "yang tidak diketahui"
    ket = ""
    if sample and sample.get("keterangan"):
        ket = f"<div class='ab-sub'><b>Tentang kejadian ini:</b> {escape(sample['keterangan'])}</div>"
    return H(f"""
    <div class='archive-banner' role='note'>
      <div class='ab-icon'>🗓️</div>
      <div>
        <div class='ab-main'>Data arsip pengamatan tanggal {escape(when)}, bukan kondisi cuaca saat ini
          (bukan peringatan dini resmi BMKG).</div>
        <div class='ab-sub'>Untuk kondisi dan peringatan cuaca terkini, buka bmkg.go.id atau aplikasi Info BMKG.</div>
        {ket}
      </div>
    </div>""")


EDGE_MARGIN_K = 5.0   # 75–79% galat model terjadi bila BT median < 5 K dari ambang (Bab IV)


def near_class_edge(bt_median):
    """Bila BT median kawasan < EDGE_MARGIN_K dari salah satu ambang, kembalikan (kelas hangat, kelas dingin)."""
    if bt_median is None or not np.isfinite(bt_median):
        return None
    pasangan = {273.0: (0, 1), 260.0: (1, 2), 235.0: (2, 3)}
    tepi = min(pasangan, key=lambda e: abs(bt_median - e))
    return pasangan[tepi] if abs(bt_median - tepi) < EDGE_MARGIN_K else None


def build_city_card(w, radius_km: float, dt_obj=None) -> str:
    """Kartu utama kota bergaya aplikasi cuaca: ikon, suhu °C besar, kategori awam.

    Tanpa Kelvin dan tanpa keyakinan model (keduanya ada di expander 'Lihat Detail Teknis').
    """
    name = escape(w["name"])
    sub = f"{escape(w['prov'])} · kawasan radius ±{dec(radius_km, 0)} km di sekeliling pusat kota"
    when = escape(wib_text(dt_obj, with_day=False)) if dt_obj else "waktu tidak diketahui"
    if not w["valid"]:
        return H(f"""
        <div class='wx' style='--c:#94A3B8; --bg:{rgba("#94A3B8", 0.12)};'>
          <div class='wx-top'><div><div class='city-name'>{name}</div><div class='wx-sub'>{sub}</div></div>
            <div class='wx-icon'>⚪</div></div>
          <div class='wx-desc' style='margin-top:14px;'>Data citra di sekitar {name} pada waktu ini tidak lengkap atau
            tidak valid, sehingga tidak dianalisis. Silakan pilih waktu atau kota lain.</div>
          <div class='wx-note'>{escape(w.get('reason') or '')}</div>
        </div>""")
    k = int(w["pred"])
    col = CLASS_COLORS[k]
    if w.get("bt_local") is not None:
        temp = f"{dec(k_to_c(w['bt_local']), 0)}°C"
        tl = (f"<span class='wx-tlabel'>☁️ Suhu PUNCAK AWAN</span><br>di atas <b>{name}</b> · "
              f"{escape(temp_phrase(w['bt_local']).split(':')[0])}"
              "<span class='wx-notair'>Bukan suhu udara di darat: diukur satelit di puncak awan, "
              "beberapa kilometer di atas permukaan.</span>")
    else:
        temp, tl = "–", "suhu puncak awan di titik kota tidak tersedia"
    catatan = ""
    if not w.get("in_train_area", True):
        catatan += (f"<div class='wx-flag'>ℹ️ {name} berada di luar wilayah data latih model, sehingga hasil untuk "
                    "kota ini perlu dibaca lebih hati-hati.</div>")
    tepi = near_class_edge(w.get("bt_median"))
    if tepi is not None:
        lo_k, hi_k = tepi
        catatan += (f"<div class='wx-flag'>↔️ Suhu puncak awan di kawasan sekitar ({dec(k_to_c(w['bt_median']), 0)} °C) dekat dengan "
                    f"batas antara <b>{escape(PUBLIC_NAMES[lo_k])}</b> dan <b>{escape(PUBLIC_NAMES[hi_k])}</b>. "
                    "Pada suhu seperti ini, kategori bisa saja termasuk salah satu dari keduanya.</div>")
    beda = ""
    if w.get("bt_local") is not None and proxy_label(w["bt_local"]) != k:
        arah = "lebih dingin" if proxy_label(w["bt_local"]) > k else "lebih hangat"
        beda = (f"<div class='wx-note'>Tepat di atas {name}, puncak awannya {arah} daripada kawasan sekitarnya. "
                "Kategori di atas mengikuti kondisi kawasan secara keseluruhan.</div>")
    return H(f"""
    <div class='wx' style='--c:{col}; --bg:{rgba(col, 0.13)};'>
      <div class='wx-top'>
        <div><div class='city-name'>{name}</div><div class='wx-sub'>{sub}</div></div>
        <div class='wx-icon'>{CLASS_ICON[k]}</div>
      </div>
      <div class='wx-main'><div class='wx-temp'>{temp}</div><div class='wx-tl'>{tl}</div></div>
      <div class='wx-cat'><i></i>{escape(PUBLIC_NAMES[k])}</div>
      <div class='wx-desc'>{escape(CLASS_BRIEF[k])}</div>
      <div class='wx-weather'><b>Cuaca yang mungkin terjadi saat itu:</b> {escape(CLASS_WEATHER[k])}</div>
      {catatan}
      <div class='wx-meta'>
        <span>Puncak awan di kawasan sekitar umumnya <b>{dec(k_to_c(w['bt_median']), 0)} °C</b></span>
        <span>Data arsip <b>{when}</b></span>
      </div>
      {beda}
      <div class='wx-note'>Kategori menggambarkan kondisi awan secara umum dalam radius ±{dec(radius_km, 0)} km dari pusat
        {name}, bukan cuaca tepat di titik kota. Arti setiap kategori dijelaskan di bagian
        <b>Pelajari Arti 4 Kategori Awan</b> tepat di bawah kartu ini.</div>
    </div>""")


def build_legend_row(cres) -> str:
    """Ringkasan jumlah kota per kategori — sekaligus legenda ikon untuk daftar kota."""
    n = {k: sum(1 for w in cres["windows"] if w["valid"] and int(w["pred"]) == k) for k in range(4)}
    bad = sum(1 for w in cres["windows"] if not w["valid"])
    parts = [f"<span>{CLASS_ICON[k]} {escape(PUBLIC_NAMES[k])}: <b>{n[k]} kota</b></span>" for k in (3, 2, 1, 0)]
    if bad:
        parts.append(f"<span>⚪ Data tidak valid: <b>{bad} kota</b></span>")
    return f"<div class='legend-row'>{''.join(parts)}</div>"


def city_pill_label(w) -> str:
    return f"{CLASS_ICON[int(w['pred'])] if w['valid'] else '⚪'} {w['name']}"


def _pill_ke_kota() -> None:
    """Pil kota diketuk → samakan pilihan kota (kotak pencarian ikut berubah)."""
    v = st.session_state.get("public_city_pills")
    if v:
        st.session_state["public_city"] = v


def build_city_tech(w, cres, arch: str) -> str:
    """Isi expander 'Lihat Detail Teknis': Kelvin, keyakinan, koordinat, ukuran jendela."""
    r = cres.get("radius_km", PS / 2 * 0.05 * 111)
    rows = [("Koordinat pusat kota", f"{lat_str(w['lat'], 3)}, {lon_str(w['lon'], 3)}"),
            ("Jendela analisis (sliding window)",
             f"{PS}×{PS} piksel ≈ {dec(2 * r, 0)} × {dec(2 * r, 0)} km (radius ±{dec(r, 0)} km), berpusat di piksel terdekat kota")]
    if w.get("win_lat"):
        (s, n), (wb, eb) = w["win_lat"], w["win_lon"]
        rows.append(("Batas jendela", f"{lat_str(n, 2)} – {lat_str(s, 2)} · {lon_str(wb, 2)} – {lon_str(eb, 2)}"))
    if w.get("bt_local") is not None:
        rows.append(("Suhu kecerahan di titik kota", f"{dec(w['bt_local'], 1)} K ({dec(k_to_c(w['bt_local']), 1)} °C)"))
    if w["valid"]:
        k, px = int(w["pred"]), proxy_label(w["bt_median"])
        rows += [
            ("BT median / minimum jendela", f"{dec(w['bt_median'], 1)} K / {dec(w['bt_min'], 1)} K"),
            ("Kelas CNN", f"{k}: {escape(LABEL_NAMES[k])}"),
            ("Keyakinan model (softmax)", fmt_pct(w["confidence"] * 100, 1)),
            ("Probabilitas per kelas", " · ".join(f"{i}: {dec(p * 100, 1)}%" for i, p in enumerate(w["proba"]))),
            ("Label proksi aturan ambang (BT median)",
             f"{px}: {escape(LABEL_NAMES[px])} — {'sama dengan' if px == k else '<b>berbeda dari</b>'} kelas CNN"),
        ]
    else:
        rows.append(("Status", escape(w.get("reason") or "tidak valid")))
    rows += [("Model", escape(ARCH_DISPLAY.get(arch, arch))), ("Waktu citra (UTC)", escape(cres.get("datetime", "-"))),
             ("Berkas", escape(cres.get("filename", "-")))]
    notes = ("<div class='note'>Jendela berpusat di kota dipakai khusus untuk tampilan masyarakat. Jendela ini "
             f"<b>tidak termasuk</b> {fmt_int(DATASET_N)} patch evaluasi model; metrik akurasi di naskah dan di Mode "
             "Eksplorasi Teknis berasal dari evaluasi baku pada kisi tetap. Pembacaan grid NetCDF diperlebar "
             "melampaui crop data latih agar jendela kota di tepi wilayah tetap utuh.</div>")
    if not w.get("in_train_area", True):
        notes += ("<div class='note'>Pusat kota ini berada di luar wilayah yang tercakup patch data latih "
                  "(±104,8–108,0° BT; 5,83–7,43° LS). Model tetap diterapkan karena sensor dan rentang suhunya sama, "
                  "tetapi kinerjanya di lokasi ini belum diuji.</div>")
    return stat_rows(rows) + notes


def public_report(cres, selected: str, sample) -> str:
    when = wib_text(cres.get("dt_obj"))
    w = next(x for x in cres["windows"] if x["name"] == selected)
    r = cres.get("radius_km", 89)
    lines = [
        f"# Ringkasan Pemantauan Kondisi Awan — {selected}",
        "",
        f"Data arsip pengamatan tanggal {wib_text(cres.get('dt_obj'), with_day=False)}, bukan kondisi cuaca saat ini "
        "(bukan peringatan dini resmi BMKG).",
        "",
        f"Waktu citra   : {when}",
        f"Musim         : {season_text(cres.get('season'))}",
        f"Sumber data   : {SENSOR_TAG} (arsip)",
        f"Berkas        : {cres.get('filename', '-')}",
    ]
    if sample and sample.get("keterangan"):
        lines.append(f"Keterangan    : {sample['keterangan']}")
    lines += ["", f"## {selected} ({w['prov']})"]
    if w["valid"]:
        lines += [f"- Kategori: {PUBLIC_NAMES[int(w['pred'])]}"]
        if w.get("bt_local") is not None:
            lines.append(f"- Suhu puncak awan di atas kota: {k_to_c(w['bt_local']):.0f} °C ({temp_phrase(w['bt_local'])})")
        lines += [f"- Suhu puncak awan umum di kawasan sekitar: {k_to_c(w['bt_median']):.0f} °C",
                  f"- Cakupan: kawasan ±{2 * r:.0f} × {2 * r:.0f} km yang berpusat di {selected}, bukan cuaca tepat di titik kota."]
    else:
        lines.append(f"- Data tidak valid: {w.get('reason', '')}")
    lines += ["", "## Kota lain pada waktu yang sama"]
    for k in (3, 2, 1, 0):
        names = [x["name"] for x in cres["windows"] if x["valid"] and int(x["pred"]) == k]
        if names:
            lines.append(f"- {PUBLIC_NAMES[k]}: {', '.join(sorted(names))}")
    bad = [x["name"] for x in cres["windows"] if not x["valid"]]
    if bad:
        lines.append(f"- Data tidak valid: {', '.join(sorted(bad))}")
    lines += ["", "## Arti kategori"]
    lines += [f"- {PUBLIC_NAMES[k]} ({CLASS_RANGE_C[k]}): {CLASS_SKY[k]} {CLASS_WEATHER[k]} {CLASS_REMEMBER[k]}" for k in range(4)]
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


def _legacy_comparison_table(best: str) -> str:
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
        "<div class='note'><b>Angka lama (satu run, split per timestamp) sebelum revisi.</b> Salin "
        "<code>hasil_evaluasi.json</code> dari folder <code>hasil_revisi_v3/deploy/</code> (notebook Tahap 1) ke "
        "<code>models/</code> agar tabel ini menampilkan rerata ± SD lima seed dengan split per hari.</div>")
    return card("Evaluasi komparatif arsitektur transfer learning", table,
                kicker="Model benchmark", meta="metrik lama — perlu diperbarui")


def build_comparison_table() -> str:
    best = best_arch() or "resnet50"
    ev = current_eval()
    if ev is None:
        return _legacy_comparison_table(best)
    cols = [("akurasi", "Akurasi", 1, True), ("f1_makro", "F1 makro", 1, True),
            ("recall_3", "Recall Deep Conv.", 1, True), ("presisi_3", "Presisi Deep Conv.", 1, True),
            ("kappa", "Kappa", 3, False)]
    models_ = ev["model"]
    tops = {m: max((models_[a]["metrik_rerata"].get(m) or -1) for a in models_) for m, _, _, _ in cols}
    rows = []
    for key, name in ARCH_DISPLAY.items():
        if key not in models_:
            continue
        mr, ms = models_[key]["metrik_rerata"], models_[key]["metrik_sd"]
        is_best = key == best

        def cell(m, d, pct):
            v, s = mr.get(m), ms.get(m)
            if v is None:
                return "<span class='dim'>—</span>"
            txt = dec(v, d) + ("%" if pct else "")
            if s is not None:
                txt += f" <span class='dim'>± {dec(s, d)}</span>"
            if abs(v - tops[m]) < 1e-9:
                txt += "<span class='top'>▲</span>"
            return txt

        cells = "".join(f"<td class='n'>{cell(m, d, p)}</td>" for m, _, d, p in cols)
        badge = "<span class='badge'>Terpilih</span>" if is_best else ""
        ckpt = "<span class='ok'>✓ tersedia</span>" if ckpt_exists(key) else "<span class='dim'>✗ belum ada</span>"
        rows.append(f"<tr class='{'best' if is_best else ''}'><td><b>{name}</b>{badge}</td>{cells}"
                    f"<td class='n'>{dec(PARAMS_M[key], 1)} jt</td><td class='n'>{ckpt}</td></tr>")
    head = "".join(f"<th>{lab}</th>" for _, lab, _, _ in cols)
    n_seed = len(next(iter(models_.values())).get("confusion_matrix_per_seed", {})) or "beberapa"
    table = (f"<div class='tscroll'><table class='dtable'><thead><tr><th>Arsitektur</th>{head}<th>Parameter</th>"
             f"<th>Checkpoint</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>")
    note = (f"<div class='note'>Rerata ± SD atas {n_seed} seed pelatihan pada data uji yang sama (n = {ev['n_uji']} "
            f"patch, split per hari dari dataset {fmt_int(DATASET_N)} patch). ▲ = rerata tertinggi. Model terpilih: "
            f"{escape(ARCH_DISPLAY.get(ev.get('arsitektur_terpilih'), str(ev.get('arsitektur_terpilih'))))} "
            f"(seed wakil {ev.get('seed_wakil')}), dipilih dengan kriteria (F1 makro + Recall Deep Conv.)/2 pada data "
            "validasi. Selisih rerata yang lebih kecil daripada SD-nya tidak dapat dianggap bermakna; uji McNemar "
            "per seed dilaporkan di naskah Bab IV.</div>")
    return card("Evaluasi komparatif arsitektur transfer learning", table + note, kicker="Model benchmark",
                meta=f"sumber: models/hasil_evaluasi.json · {escape(str(ev.get('dibuat', ''))[:10])}")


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
        ("Jendela kota", f"{PS}×{PS} px", "Mode Masyarakat · radius ±89 km"),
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
        "# Laporan Teknis Klasifikasi Awan (Himawari-9 IR1)",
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
    kota = sorted(fc3.KOTA, key=lambda c: (c[3] != "Jawa Barat", c[0]))
    city_names = [c[0] for c in kota]
    prov = {c[0]: c[3] for c in kota}
    if st.session_state.get("public_city") not in city_names:
        st.session_state["public_city"] = DEFAULT_CITY if DEFAULT_CITY in city_names else city_names[0]

    c1, c2 = st.columns([3, 2])
    with c1:
        st.selectbox("Waktu pengamatan (arsip)", names, key="public_sample",
                     format_func=lambda n: by_name[n]["label"],
                     help="Daftar ini berisi citra satelit arsip yang telah disiapkan peneliti.")
    with c2:
        st.selectbox("Cari kabupaten/kota", city_names, key="public_city",
                     format_func=lambda n: f"{n} ({prov[n]})",
                     help="Bisa juga dengan mengetuk nama kota pada daftar di bawah.")
    sample = by_name[st.session_state["public_sample"]]
    city = st.session_state["public_city"]

    with st.spinner("Membaca citra satelit dan menganalisis awan di sekitar kota …"):
        cres = run_city_safe(sample["path"], sample["key"], arch)
    if "error" in cres:
        show_setup_problem("Citra ini tidak dapat dianalisis. Silakan pilih waktu lain.", escape(cres["error"]))
        return
    st.session_state["public_result"] = cres
    wmap = {w["name"]: w for w in cres["windows"]}
    w = wmap[city]
    r_km = cres.get("radius_km", PS / 2 * 0.05 * 111)

    md(build_archive_banner(cres.get("dt_obj"), sample))

    # Daftar kota bergaya aplikasi cuaca: ikon kategori per kota, ketuk untuk melihat detail.
    md(build_legend_row(cres))
    st.session_state["public_city_pills"] = city
    pills = getattr(st, "pills", None)
    if pills is not None:
        pills("Semua kota · ketuk untuk melihat detail", city_names, key="public_city_pills",
              format_func=lambda n: city_pill_label(wmap[n]), on_change=_pill_ke_kota)
    else:  # Streamlit lama tanpa st.pills
        st.radio("Semua kota · ketuk untuk melihat detail", city_names, key="public_city_pills", horizontal=True,
                 format_func=lambda n: city_pill_label(wmap[n]), on_change=_pill_ke_kota)

    md(build_city_card(w, r_km, cres.get("dt_obj")))
    with st.expander("Pelajari Arti 4 Kategori Awan"):
        md(build_class_legend())

    rkey = (sample["key"], arch)
    map_png = cached_png("city_map", rkey, cres, (city,))
    md(card("Di mana awannya?", img_html(map_png, f"Peta kondisi awan per kota, kawasan analisis {city}")
            + "<div class='note'><b>Cara membaca:</b> warna latar adalah suhu puncak awan dari satelit. Kuning pucat "
              "berarti hangat (langit cerah atau awan rendah); makin biru tua, makin dingin dan makin tinggi awannya. "
              "Titik berwarna adalah kota beserta kategorinya. Kotak "
              f"bergaris adalah kawasan radius ±{dec(r_km, 0)} km yang dianalisis untuk {escape(city)}.</div>",
            kicker="Peta", meta=escape(wib_text(cres.get("dt_obj")))))

    with st.expander("Lihat Detail Teknis"):
        md(build_city_tech(w, cres, arch))

    d1, d2 = st.columns(2)
    stem = f"{Path(sample['name']).stem}_{city.lower().replace(' ', '_')}"
    with d1:
        st.download_button("⤓  Unduh ringkasan (teks)", public_report(cres, city, sample).encode("utf-8"),
                           file_name=f"ringkasan_awan_{stem}.md", mime="text/markdown", **STRETCH)
    with d2:
        st.download_button("⤓  Unduh peta (gambar PNG)", map_png,
                           file_name=f"peta_awan_{stem}.png", mime="image/png", **STRETCH)

    ev = current_eval()
    best = best_arch() or "resnet50"
    if ev and best in ev["model"]:
        acc_txt = (f"Pada pengujian baku dengan {ev['n_uji']} contoh kawasan, model yang dipakai di sini "
                   f"mengelompokkan rata-rata {dec(ev['model'][best]['metrik_rerata']['akurasi'], 1)}% contoh ke "
                   "kategori yang sama dengan label rujukan (rerata lima kali pelatihan ulang).")
    else:
        acc_txt = (f"Pada pengujian dengan {TEST_N} contoh kawasan, model terbaik mengelompokkan "
                   f"{dec(MODEL_SPECS.get(best, MODEL_SPECS['resnet50'])['accuracy'], 1)}% contoh ke kategori yang sama "
                   "dengan label rujukan.")
    with st.expander("❓ Pertanyaan umum"):
        md(H(f"""
        <div class='zone-desc'><b>Apakah ini peringatan dini cuaca?</b><br>
        Bukan. Ini prototipe penelitian yang menampilkan kondisi awan dari citra satelit arsip. Peringatan dini
        cuaca resmi di Indonesia dikeluarkan oleh BMKG.</div>
        <div class='zone-desc'><b>Dari mana datanya?</b><br>
        Dari satelit cuaca Himawari-9 milik Jepang, kanal inframerah 10,4 μm, yang mengukur suhu puncak awan.
        Data diproses ulang dari arsip, sehingga bukan kondisi saat ini.</div>
        <div class='zone-desc'><b>Mengapa kota yang berdekatan sering sama kategorinya?</b><br>
        Model membaca citra dalam kotak 32 × 32 piksel; satu piksel citra berukuran sekitar 5,5 km. Kotak itu
        diletakkan dengan kota di tengahnya, sehingga hasilnya menggambarkan kondisi awan dalam radius
        ±{dec(r_km, 0)} km dari pusat kota. Kotak kota-kota yang berdekatan sebagian besar saling menumpuk.</div>
        <div class='zone-desc'><b>Seberapa tepat hasilnya?</b><br>
        {acc_txt} Label rujukan itu ditentukan dari suhu puncak awan, bukan dari pengamatan hujan di darat,
        sehingga kategori di sini menggambarkan <b>jenis awan</b>, bukan memastikan hujan terjadi di lokasi Anda.
        Kotak yang berpusat di kota memakai model yang sama, tetapi tidak termasuk dalam pengujian tersebut.</div>"""))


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
        if current_eval() is not None:
            md(card("Confusion matrix data uji", img_html(cached_png("cm", ("cm", best_arch(), eval_signature())),
                                                          "Confusion matrix lima seed")
                    + "<div class='note'>Jumlah prediksi atas semua seed pada data uji yang sama; persen dihitung per "
                      "baris (label proksi). Angka diambil dari <code>models/hasil_evaluasi.json</code>, bukan ditulis "
                      "tangan.</div>", kicker="Confusion matrix"))
        e1, e2 = st.columns([6, 5])
        with e1:
            bar_note = ("batang galat = ± SD antar-seed" if current_eval() is not None else "batang galat = IK 95% Wilson")
            md(card("Akurasi vs skala komputasi",
                    img_html(cached_png("efficiency", ("eff", best_arch(), eval_signature())), "Akurasi vs parameter")
                    + f"<div class='note'>Sumbu-x logaritmik; {bar_note}. Titik biru tua = model "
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
        "Prototipe **pemantauan kondisi awan** di sekitar kota-kota Jawa Barat dari arsip citra satelit "
        "Himawari-9 kanal inframerah 10,4 μm, menggunakan model *Convolutional Neural Network* "
        "(ResNet-50, VGG-16, MobileNetV2).\n\n"
        "**Bukan layanan peringatan dini resmi.** Informasi cuaca resmi: BMKG (bmkg.go.id / aplikasi Info BMKG)."
    )
    st.markdown("### Status sistem")
    ck = "\n".join(f"- {n}: {'✅ siap' if ckpt_exists(k) else '⬜ belum ada'}" for n, k in ARCH_OPTIONS.items())
    st.markdown(f"- Device: `{str(fc3.device).upper()}`\n- Streamlit: `{st.__version__}`\n{ck}")
    st.caption(ATTRIBUTION)

h_left, h_right = st.columns([5, 2])
with h_left:
    md(build_hero())
with h_right:
    mode = st.radio("Tampilan", [MODE_PUBLIC, MODE_TECH], key="mode_switch")

if mode == MODE_PUBLIC:
    render_public()
else:
    md(build_disclaimer())
    render_technical()

md(f"<div class='foot'>{escape(ATTRIBUTION)} · Data: {escape(SENSOR_TAG)} (arsip) · "
   "Sistem pemantauan informatif untuk edukasi & riset — bukan peringatan dini resmi BMKG.</div>")

