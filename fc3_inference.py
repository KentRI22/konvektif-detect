# fc3_inference.py
# ════════════════════════════════════════════════════════════════════════
# FC3 — Modul Inferensi Deteksi Awan Konvektif Himawari-9 (IR1 / tbb_13)
# Diimport oleh app.py (FC4 — Dashboard Streamlit).
#
# API utama:
#   load_model(model_dir, arch)            -> (model, arch)
#   build_cam_engine(model, arch)          -> GradCAM engine
#   get_best_arch(model_dir)               -> str | None
#   run_inference(filepath, model, cam_engine=None, conf_threshold=0.7)
#                                          -> dict hasil (atau {"error": ...})
#
# Preprocessing (read_and_crop, extract_patches, normalisasi 180–330 K,
# transform Resize 224 + Normalize ImageNet) IDENTIK dengan notebook training.
# ════════════════════════════════════════════════════════════════════════

import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
import netCDF4 as nc
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# ── Konstanta (identik dengan training) ─────────────────────────────────
SCALE = 0.009999999776482582
OFFSET = 273.1499938964844
FILL = -32768
LAT_MIN, LAT_MAX = -7.85, -5.83
LON_MIN, LON_MAX = 104.8, 108.88
PATCH_SIZE = 32
NUM_CLASSES = 4
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

LABEL_NAMES = {
    0: "Low Cloud / Clear Sky",
    1: "Mid-level Cloud",
    2: "Moderate Convection",
    3: "Deep Convection",
}
LABEL_COLORS = {
    0: "#93C5FD",  # biru muda
    1: "#FCD34D",  # kuning
    2: "#F97316",  # oranye
    3: "#DC2626",  # merah
}

SUPPORTED_ARCHS = ("resnet50", "vgg16", "mobilenet_v2")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Transform identik dengan val_tf di notebook training
infer_tf = T.Compose([
    T.Resize((224, 224)),
    T.Normalize(MEAN, STD),
])


# ════════════════════════════════════════════════════════
# MODEL
# ════════════════════════════════════════════════════════
def get_best_arch(model_dir="models", default=None):
    """Baca best_arch.txt (hasil training). Return `default` jika tidak ada."""
    path = os.path.join(model_dir, "best_arch.txt")
    if os.path.exists(path):
        with open(path) as f:
            val = f.read().strip()
        if val:
            return val
    return default


def load_model(model_dir="models", arch=None):
    """
    Build arsitektur CNN + load checkpoint `best_<arch>.pth`.
    Return: (model dalam mode eval, nama arch).
    """
    if arch is None:
        arch = get_best_arch(model_dir)
        if arch is None:
            raise FileNotFoundError(
                f"best_arch.txt tidak ditemukan di '{model_dir}'. "
                f"Pilih arsitektur secara eksplisit atau salin file tersebut.")

    if arch == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    elif arch == "vgg16":
        m = models.vgg16(weights=None)
        m.classifier[6] = nn.Linear(4096, NUM_CLASSES)
    elif arch == "mobilenet_v2":
        m = models.mobilenet_v2(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, NUM_CLASSES)
    else:
        raise ValueError(
            f"Arsitektur tidak dikenal: '{arch}'. Pilihan: {SUPPORTED_ARCHS}")

    ckpt = os.path.join(model_dir, f"best_{arch}.pth")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan: {ckpt}\n"
            f"Salin best_{arch}.pth hasil training ke folder '{model_dir}'.")

    m.load_state_dict(torch.load(ckpt, map_location=device))
    m.to(device).eval()
    return m, arch


def get_target_layer(model, arch):
    """Target layer Grad-CAM per arsitektur (post-activation terakhir)."""
    if arch == "resnet50":
        return [model.layer4[-1]]
    elif arch == "vgg16":
        return [model.features[-2]]   # ReLU setelah conv terakhir
    return [model.features[-1]]       # MobileNetV2: ConvBNReLU penuh


def build_cam_engine(model, arch):
    """Buat engine Grad-CAM untuk model tertentu."""
    return GradCAM(model=model, target_layers=get_target_layer(model, arch))


# ════════════════════════════════════════════════════════
# PREPROCESSING (identik dengan training)
# ════════════════════════════════════════════════════════
def read_and_crop(filepath):
    """Baca NetCDF Himawari-9 dan crop ke Jawa Barat. Return bt_jb, lat_jb, lon_jb."""
    ds = nc.Dataset(filepath, "r")
    try:
        ds.set_auto_maskandscale(False)
        lat = ds.variables["latitude"][:]
        lon = ds.variables["longitude"][:]
        raw = ds.variables["tbb_13"][:]
    finally:
        ds.close()

    bt = np.where(raw == FILL, np.nan,
                  raw.astype(np.float32) * SCALE + OFFSET)
    li = np.where((lat >= LAT_MIN) & (lat <= LAT_MAX))[0]
    lo = np.where((lon >= LON_MIN) & (lon <= LON_MAX))[0]
    return bt[np.ix_(li, lo)], lat[li], lon[lo]


def get_season(month):
    return "hujan" if month in [10, 11, 12, 1, 2, 3] else "kemarau"


def get_region(lon_c):
    """Pembagian 2 zona bujur."""
    return "jabar_barat" if lon_c < 106.4 else "jabar_timur"


def normalize_patch(patch):
    """Normalisasi rentang tetap 180–330 K (identik training)."""
    return np.clip((patch - 180) / (330 - 180), 0, 1).astype(np.float32)


def parse_datetime(fname):
    """Ambil timestamp dari nama file NC_H09_YYYYMMDD_HHMM_*.nc (None jika gagal)."""
    parts = os.path.splitext(fname)[0].split("_")
    try:
        return datetime.strptime(f"{parts[2]}_{parts[3]}", "%Y%m%d_%H%M")
    except (IndexError, ValueError):
        return None


def extract_patches(bt_jb, lat_jb, lon_jb, dt_obj=None):
    """Segmentasi patch 32×32 non-overlap; patch ber-NaN / di luar 150–340 K dibuang."""
    h, w = bt_jb.shape
    lat_res = (lat_jb[-1] - lat_jb[0]) / max(h - 1, 1)
    lon_res = (lon_jb[-1] - lon_jb[0]) / max(w - 1, 1)
    patches = []
    for r in range(0, h - PATCH_SIZE + 1, PATCH_SIZE):
        for c in range(0, w - PATCH_SIZE + 1, PATCH_SIZE):
            patch = bt_jb[r:r + PATCH_SIZE, c:c + PATCH_SIZE]
            if np.isnan(patch).any():
                continue
            if patch.min() < 150 or patch.max() > 340:
                continue
            lat_c = float(lat_jb[0] + (r + PATCH_SIZE // 2) * lat_res)
            lon_c = float(lon_jb[0] + (c + PATCH_SIZE // 2) * lon_res)
            patches.append({
                "patch_norm": normalize_patch(patch),
                "patch_raw": patch,
                "lat_c": round(lat_c, 3),
                "lon_c": round(lon_c, 3),
                "row": r,
                "col": c,
                "bt_median": round(float(np.nanmedian(patch)), 2),
                "season": get_season(dt_obj.month) if dt_obj else None,
                "region": get_region(lon_c),
            })
    return patches


# ════════════════════════════════════════════════════════
# INFERENSI
# ════════════════════════════════════════════════════════
class PatchDatasetInfer(Dataset):
    """Dataset batch inferensi — tanpa augmentasi."""

    def __init__(self, patches_list):
        imgs = np.stack([p["patch_norm"] for p in patches_list])
        # (N,H,W) → (N,1,H,W) → (N,3,H,W)
        self.images = torch.FloatTensor(imgs).unsqueeze(1).repeat(1, 3, 1, 1)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return infer_tf(self.images[idx])


def run_inference(filepath, model, cam_engine=None, conf_threshold=0.7,
                  batch_size=64):
    """
    Pipeline inferensi lengkap untuk satu file NetCDF.

    Parameters
    ----------
    filepath       : path file NetCDF Himawari-9
    model          : model PyTorch (mode eval) dari load_model()
    cam_engine     : GradCAM dari build_cam_engine(); None = lewati Grad-CAM
    conf_threshold : confidence minimum patch Deep Convection untuk Grad-CAM (0–1)

    Return
    ------
    dict hasil, atau {"error": str, "filepath": str} jika gagal.
    """
    t_start = time.time()
    fname = os.path.basename(filepath)
    dt_obj = parse_datetime(fname)

    # ── Preprocessing ───────────────────────────────────
    try:
        bt_jb, lat_jb, lon_jb = read_and_crop(filepath)
    except Exception as e:
        return {"error": f"Gagal membaca NetCDF ({type(e).__name__}: {e})",
                "filepath": filepath}
    if bt_jb.size == 0:
        return {"error": "Area Jawa Barat tidak ditemukan dalam file ini.",
                "filepath": filepath}

    patches = extract_patches(bt_jb, lat_jb, lon_jb, dt_obj)
    if not patches:
        return {"error": "Tidak ada patch valid dari file ini "
                         "(semua patch berisi NaN atau di luar 150–340 K).",
                "filepath": filepath}

    # ── Inferensi batch ─────────────────────────────────
    loader = DataLoader(PatchDatasetInfer(patches), batch_size=batch_size,
                        shuffle=False)
    preds_all, probas_all = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch.to(device))
            probas = F.softmax(logits, dim=1).cpu().numpy()
            preds_all.append(probas.argmax(axis=1))
            probas_all.append(probas)
    preds = np.concatenate(preds_all)
    probas = np.concatenate(probas_all, axis=0)

    # ── Rekonstruksi peta spasial ───────────────────────
    h, w = bt_jb.shape
    n_rows, n_cols = h // PATCH_SIZE, w // PATCH_SIZE
    lat_res = (lat_jb[-1] - lat_jb[0]) / max(h - 1, 1)
    lon_res = (lon_jb[-1] - lon_jb[0]) / max(w - 1, 1)

    patch_map = np.full((n_rows, n_cols), -1, dtype=np.int32)
    proba_map = np.zeros((n_rows, n_cols, NUM_CLASSES), dtype=np.float32)
    # Koordinat pusat dihitung dari geometri grid (terisi untuk SEMUA baris/kolom,
    # termasuk patch yang dibuang), bukan hanya patch valid.
    lat_centers = lat_jb[0] + (np.arange(n_rows) * PATCH_SIZE + PATCH_SIZE // 2) * lat_res
    lon_centers = lon_jb[0] + (np.arange(n_cols) * PATCH_SIZE + PATCH_SIZE // 2) * lon_res

    for i, (p, pred, proba) in enumerate(zip(patches, preds, probas)):
        ri, ci = p["row"] // PATCH_SIZE, p["col"] // PATCH_SIZE
        if ri < n_rows and ci < n_cols:
            patch_map[ri, ci] = pred
            proba_map[ri, ci, :] = proba
        p.update({
            "pred": int(pred),
            "pred_label": LABEL_NAMES[int(pred)],
            "confidence": float(proba[int(pred)]),
            "proba": proba.tolist(),
        })

    # ── Statistik ───────────────────────────────────────
    n = len(preds)
    stats = {
        "total_patches": n,
        "datetime": dt_obj.strftime("%Y-%m-%d %H:%M UTC") if dt_obj else "Unknown",
        "season": get_season(dt_obj.month) if dt_obj else "Unknown",
        "mean_confidence": float(probas.max(axis=1).mean()),
    }
    for lbl in LABEL_NAMES:
        cnt = int((preds == lbl).sum())
        stats[f"count_{lbl}"] = cnt
        stats[f"pct_{lbl}"] = round(cnt / max(n, 1) * 100, 1)

    # ── Grad-CAM: patch Deep Convection dengan confidence tertinggi ──
    gradcam = {}
    if cam_engine is None:
        gradcam = {"info": "Grad-CAM tidak dijalankan."}
    else:
        dc = [(i, p) for i, p in enumerate(patches)
              if p["pred"] == 3 and p["confidence"] >= conf_threshold]
        if dc:
            dc.sort(key=lambda x: x[1]["confidence"], reverse=True)
            bi, bp = dc[0]
            # PatchDatasetInfer.__getitem__ SUDAH menerapkan infer_tf.
            # (Versi lama menerapkan infer_tf dua kali → normalisasi ganda.)
            img_t = PatchDatasetInfer([bp])[0].unsqueeze(0).to(device)
            gc_map = cam_engine(input_tensor=img_t,
                                targets=[ClassifierOutputTarget(3)])[0]
            img_np = img_t[0].permute(1, 2, 0).detach().cpu().numpy()
            img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
            gradcam = {
                "patch_idx": bi,
                "lat_c": bp["lat_c"],
                "lon_c": bp["lon_c"],
                "bt_median": bp["bt_median"],
                "confidence": bp["confidence"],
                "n_candidates": len(dc),
                "threshold": conf_threshold,
                "gradcam_map": gc_map,
                "overlay": show_cam_on_image(img_np.astype(np.float32), gc_map,
                                             use_rgb=True),
                "raw_image": img_np,
            }
        else:
            n_dc = stats["count_3"]
            gradcam = {
                "threshold": conf_threshold,
                "info": (f"Tidak ada patch Deep Convection dengan confidence "
                         f"≥ {conf_threshold:.2f}"
                         + (f" ({n_dc} patch Deep Convection terdeteksi, semuanya di bawah threshold)."
                            if n_dc else " (tidak ada patch Deep Convection pada citra ini).")),
            }

    return {
        "filepath": filepath, "filename": fname, "dt_obj": dt_obj,
        "bt_jb": bt_jb, "lat_jb": lat_jb, "lon_jb": lon_jb,
        "patch_map": patch_map, "proba_map": proba_map,
        "lat_centers": lat_centers, "lon_centers": lon_centers,
        "patches": patches, "stats": stats, "gradcam": gradcam,
        "n_rows": n_rows, "n_cols": n_cols,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
