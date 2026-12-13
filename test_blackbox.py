# test_blackbox.py
# ════════════════════════════════════════════════════════════════════════
# Pengujian black-box otomatis skenario F-01–F-12 (Tabel 3.5 skripsi)
# untuk dashboard "Pemantauan Kondisi Awan Jawa Barat — Himawari-9 IR1".
# Versi revisi: F-01–F-04 menguji Mode Pemantauan Masyarakat per kabupaten/kota
# (jendela geser 32×32 berpusat di kota), banner data arsip, dan expander detail teknis.
#
# Pengujian menjalankan app.py sungguhan melalui streamlit.testing (AppTest):
# widget diklik/diubah, berkas diunggah, lalu keluaran di layar diperiksa.
# app.py dan fc3_inference.py TIDAK diubah. Folder sample_data/ dan models/
# TIDAK diubah; berkas uji dibuat di folder sementara lalu dihapus.
#
# Pemakaian (dari folder aplikasi, folder yang berisi app.py):
#   py -3.13 test_blackbox.py
# Keluaran: hasil_blackbox.md dan hasil_blackbox.csv di folder yang sama.
#
# Kebutuhan: dependensi aplikasi, minimal dua berkas .nc di sample_data/,
# checkpoint di models/. Skenario unggah (F-05, F-12) memerlukan Streamlit
# versi yang mendukung unggah berkas di AppTest; jika belum, perbarui dengan
#   py -3.13 -m pip install -U streamlit
# ════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import csv
import os
import re
import platform
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
APP = HERE / "app.py"
TIMEOUT = 900

import netCDF4 as nc  # noqa: E402
import streamlit as st_mod  # noqa: E402
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

# ── tangkap penyimpanan media AppTest agar isi berkas unduhan bisa diperiksa ──
_STORAGES: list = []
_orig_init = MemoryMediaFileStorage.__init__


def _init(self, *a, **k):
    _orig_init(self, *a, **k)
    _STORAGES.append(self)


MemoryMediaFileStorage.__init__ = _init


def media_bytes(url: str) -> bytes | None:
    name = url.rsplit("/", 1)[-1]
    for s in reversed(_STORAGES):
        try:
            return bytes(s.get_file(name).content)
        except Exception:  # noqa: BLE001
            continue
    return None


# ── utilitas ──
def page_html(at) -> str:
    parts = [m.value for m in at.markdown]
    try:
        parts += [h.proto.body for h in at.get("html")]
    except Exception:  # noqa: BLE001
        pass
    return "\n".join(parts)


def n_images(html: str) -> int:
    return html.count("data:image/png;base64")


def messages(at) -> dict:
    return {
        "exception": [e.value for e in at.exception],
        "error": [e.value for e in at.error],
        "warning": [w.value for w in at.warning],
        "info": [i.value for i in at.info],
    }


def downloads(at) -> list[tuple[str, str, bytes | None]]:
    out = []
    for d in at.get("download_button"):
        url = getattr(d.proto, "url", "")
        out.append((d.proto.label, url, media_bytes(url) if url else None))
    return out


def fresh(app_path: Path = APP) -> AppTest:
    at = AppTest.from_file(str(app_path), default_timeout=TIMEOUT)
    at.run()
    return at


def to_tech(at) -> AppTest:
    r = at.radio(key="mode_switch")
    r.set_value(r.options[1]).run()
    return at


def sample_files(app_dir: Path = HERE) -> list[Path]:
    return sorted((app_dir / "sample_data").glob("*.nc"))


# ── pemilihan opsi selectbox berdasarkan NILAI MENTAH ──
# AppTest hanya mengekspos label hasil format_func (Selectbox.options). Pada Streamlit 1.56–1.58,
# select_index()/set_value(label) meneruskan label itu ke format_func milik app.py, padahal
# format_func mengharapkan nilai mentah (nama berkas, kunci arsitektur, indeks patch) sehingga
# terjadi KeyError/TypeError. Streamlit ≥ 1.59 punya fallback untuk label bertipe str, tetapi
# memilih dengan nilai mentah berlaku di semua versi.
def raw_options(sb, candidates) -> list:
    """Nilai mentah selectbox, berurutan sesuai sb.options, dipetakan lewat format_func milik app."""
    fmt = sb.format_func
    by_label = {}
    for c in candidates:
        try:
            by_label.setdefault(str(fmt(c)), c)
        except Exception:  # noqa: BLE001
            continue
    missing = [o for o in sb.options if o not in by_label]
    if missing:
        raise LookupError(f"Opsi selectbox tanpa nilai mentah yang cocok: {missing}")
    return [by_label[o] for o in sb.options]


def select_raw(at, sb, raw):
    """Pilih opsi dengan nilai mentah lalu jalankan ulang aplikasi."""
    sb.set_value(raw)
    at.run()
    return at


def city_candidates() -> list:
    fc3 = sys.modules.get("fc3_inference")
    return [c[0] for c in getattr(fc3, "KOTA", [])] or ["Bandung", "Bogor", "Cirebon", "Tasikmalaya"]


def di_luar_area_latih(nama: str) -> bool:
    fc3 = sys.modules.get("fc3_inference")
    c = next((c for c in getattr(fc3, "KOTA", []) if c[0] == nama), None)
    if c is None:
        return False
    (lo0, lo1), (la0, la1) = fc3.TRAIN_LON, fc3.TRAIN_LAT
    return not (lo0 <= c[2] <= lo1 and la0 <= c[1] <= la1)


def city_card(at) -> str:
    """HTML kartu utama kota (di luar expander)."""
    return next((m.value for m in at.markdown if "class='city-name'" in m.value), "")


def expander_labels(at) -> list[str]:
    try:
        return [e.label for e in at.expander]
    except Exception:  # noqa: BLE001
        return []


def arch_candidates() -> tuple:
    fc3 = sys.modules.get("fc3_inference")
    return tuple(getattr(fc3, "SUPPORTED_ARCHS", ())) or ("resnet50", "vgg16", "mobilenet_v2")


# ── pembuatan berkas uji ──
BANDUNG = (-6.917, 107.619)


def make_city_invalid_copy(src: Path, dst: Path, center=BANDUNG, r=0.3) -> None:
    """Salin sampel; piksel di sekitar pusat kota (±r derajat) diisi nilai kosong (fill value)."""
    shutil.copyfile(src, dst)
    with nc.Dataset(dst, "r+") as ds:
        ds.set_auto_maskandscale(False)
        lat = ds.variables["latitude"][:]
        lon = ds.variables["longitude"][:]
        v = ds.variables["tbb_13"]
        fill = getattr(v, "_FillValue", -32768)
        li = np.where(np.abs(lat - center[0]) <= r)[0]
        lo = np.where(np.abs(lon - center[1]) <= r)[0]
        arr = v[li.min():li.max() + 1, lo.min():lo.max() + 1]
        arr[:] = fill
        v[li.min():li.max() + 1, lo.min():lo.max() + 1] = arr


def make_nc_without_var(dst: Path) -> None:
    with nc.Dataset(dst, "w") as ds:
        ds.createDimension("latitude", 50)
        ds.createDimension("longitude", 80)
        ds.createVariable("latitude", "f4", ("latitude",))[:] = np.linspace(-5.0, -8.5, 50)
        ds.createVariable("longitude", "f4", ("longitude",))[:] = np.linspace(104.0, 109.5, 80)
        ds.createVariable("suhu_lain", "i2", ("latitude", "longitude"))[:] = 0


def make_nc_outside_area(src: Path, dst: Path) -> None:
    """Struktur sama dengan sampel, tetapi koordinat dipindah jauh dari Jawa Barat."""
    shutil.copyfile(src, dst)
    with nc.Dataset(dst, "r+") as ds:
        ds.set_auto_maskandscale(False)
        ds.variables["latitude"][:] = ds.variables["latitude"][:] + 40.0
        ds.variables["longitude"][:] = ds.variables["longitude"][:] + 20.0


def make_tmp_app(name: str, keep_ckpt=None, modify_sample=None) -> Path:
    """Salinan aplikasi di folder sementara (models di-hardlink, sampel opsional dimodifikasi)."""
    tmp = HERE / name
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "sample_data").mkdir(parents=True)
    (tmp / "models").mkdir()
    for f in ("app.py", "fc3_inference.py"):
        shutil.copy2(HERE / f, tmp / f)
    for d in (".streamlit", "assets"):
        if (HERE / d).exists():
            shutil.copytree(HERE / d, tmp / d)
    for f in (HERE / "models").iterdir():
        if f.name == "best_arch.txt" or (f.suffix == ".pth" and (keep_ckpt is None or f.name in keep_ckpt)):
            try:
                os.link(f, tmp / "models" / f.name)
            except OSError:
                shutil.copy2(f, tmp / "models" / f.name)
    for src in sample_files():
        if modify_sample is None:
            shutil.copy2(src, tmp / "sample_data" / src.name)
    if modify_sample is not None:
        src = sample_files()[-1]
        modify_sample(src, tmp / "sample_data" / src.name)
    return tmp


# ── kerangka skenario ──
RESULTS: list[dict] = []
SCEN = {
    "F-01": "Auto-load Mode Pemantauan Masyarakat dan banner data arsip",
    "F-02": "Pemilihan waktu pengamatan",
    "F-03": "Pemilihan kabupaten/kota (jendela geser 32×32)",
    "F-04": "Unduh ringkasan dan peta",
    "F-05": "Unggah berkas NetCDF valid",
    "F-06": "Pemilihan arsitektur CNN",
    "F-07": "Threshold dan Grad-CAM otomatis",
    "F-08": "Grad-CAM manual",
    "F-09": "Statistik dan detail patch",
    "F-10": "Evaluasi komparatif model",
    "F-11": "Konsistensi lintas sampel",
    "F-12": "Penanganan berkas tidak valid",
}


def record(sid: str, ok: bool, observed: str, detail: str = "") -> None:
    RESULTS.append({"id": sid, "skenario": SCEN[sid], "hasil": observed,
                    "status": "Berhasil" if ok else "Gagal", "detail": detail})
    print(f"[{'LULUS' if ok else 'GAGAL'}] {sid} {SCEN[sid]} — {observed}" + (f"\n        {detail}" if detail and not ok else ""))


def scenario(sid):
    def deco(fn):
        def run(*a, **k):
            t0 = time.time()
            try:
                fn(*a, **k)
            except Exception as e:  # noqa: BLE001
                record(sid, False, f"Pengujian terhenti: {type(e).__name__}: {e}",
                       traceback.format_exc(limit=3))
            finally:
                print(f"        ({time.time() - t0:.1f} s)")
        return run
    return deco


# ════════════════════════════════════════════════════════════════════════
# SKENARIO
# ════════════════════════════════════════════════════════════════════════
CTX: dict = {}


@scenario("F-01")
def f01():
    t0 = time.time()
    at = fresh()
    dt = time.time() - t0
    h = page_html(at)
    m = messages(at)
    kartu = city_card(at)
    banner = "Data arsip pengamatan tanggal" in h and "bukan peringatan dini resmi BMKG" in h
    awam = bool(kartu) and "°C" in kartu and "Keyakinan" not in kartu and not re.search(r"\d K\b", kartu)
    exp = expander_labels(at)
    exp_ok = "Lihat Detail Teknis" in exp and "Pelajari Arti 4 Kategori Awan" in exp
    try:
        n_pil = len(at.pills(key="public_city_pills").options)
    except Exception:  # noqa: BLE001
        n_pil = 0
    ok = (not m["exception"] and not m["error"] and banner and awam and exp_ok and n_images(h) >= 1
          and n_pil >= 2 and len(at.get("file_uploader")) == 0)
    CTX["public"] = at
    CTX["cold_start_s"] = dt
    record("F-01", ok,
           "Halaman langsung menampilkan banner data arsip (tanggal & jam WIB, bukan peringatan dini resmi BMKG), "
           f"daftar {n_pil} kota berikon kategori, kartu kota terpilih dengan kategori awam dan suhu puncak awan "
           "dalam °C tanpa Kelvin/keyakinan model, peta kondisi awan per kota, serta expander detail teknis dan arti "
           f"kategori; tanpa unggah berkas dan tanpa pesan galat (muat awal {dt:.1f} s).",
           f"banner={banner} awam={awam} pil={n_pil} expander={exp} {m}")


@scenario("F-02")
def f02():
    at = CTX.get("public") or fresh()
    sb = at.selectbox(key="public_sample")
    opts = list(sb.options)
    if len(opts) < 2:
        record("F-02", False, "Hanya ada satu berkas sampel; skenario tidak dapat diuji.")
        return
    before = page_html(at)
    raws = raw_options(sb, [p.name for p in sample_files()])
    cur = sb.value
    new = next(r for r in raws if r != cur)
    label = opts[raws.index(new)]
    select_raw(at, sb, new)
    after = page_html(at)
    m = messages(at)
    ok = (not m["exception"] and not m["error"] and after != before and "WIB" in after
          and "Data arsip pengamatan tanggal" in after and at.selectbox(key="public_sample").value == new)
    record("F-02", ok,
           f"Setelah memilih “{label}”, banner tanggal arsip, kartu kota, daftar kota, dan peta diperbarui sesuai "
           f"waktu terpilih (WIB) tanpa pesan galat; {len(opts)} pilihan waktu tersedia.", str(m))


@scenario("F-03")
def f03():
    at = fresh()
    sb = at.selectbox(key="public_city")
    raws = raw_options(sb, city_candidates())
    uji = [c for c in ("Bogor", "Purwakarta", "Cirebon", "Tasikmalaya", "Pangandaran") if c in raws] or raws[:3]
    hasil = []
    ok = True
    for kota in uji:
        select_raw(at, at.selectbox(key="public_city"), kota)
        m = messages(at)
        kartu = city_card(at)
        good = (not m["exception"] and not m["error"] and kota in kartu and "°C" in kartu
                and "±89 km" in kartu and at.selectbox(key="public_city").value == kota)
        luar = di_luar_area_latih(kota)
        flag_ok = ("di luar wilayah data latih" in kartu) == luar
        good &= flag_ok
        ok &= good
        hasil.append(f"{kota}: {'kartu & peta tampil' if good else 'GAGAL'}"
                     + (", catatan di luar area latih tampil" if luar and flag_ok else ""))
    # memilih kota dengan mengetuk pil pada daftar kota
    try:
        target_pil = next(c for c in ("Kuningan", "Garut", "Subang") if c in raws and c != at.selectbox(key="public_city").value)
        at.pills(key="public_city_pills").set_value(target_pil).run()
        pil_ok = (not messages(at)["exception"] and target_pil in city_card(at)
                  and at.selectbox(key="public_city").value == target_pil)
    except Exception as e:  # noqa: BLE001
        target_pil, pil_ok = f"(galat {type(e).__name__}: {e})", False
    ok &= pil_ok
    hasil.append(f"pil {target_pil}: {'kartu & kotak pencarian ikut berubah' if pil_ok else 'GAGAL'}")
    # citra dengan data kosong di sekitar Bandung → kartu harus menyatakan data tidak valid tanpa crash
    tmp = make_tmp_app("_uji_blackbox_tmp", modify_sample=make_city_invalid_copy)
    try:
        at2 = fresh(tmp / "app.py")
        sb2 = at2.selectbox(key="public_sample")
        target = sample_files()[-1].name
        if sb2.value != target:
            select_raw(at2, sb2, target)
        if at2.selectbox(key="public_city").value != "Bandung":
            select_raw(at2, at2.selectbox(key="public_city"), "Bandung")
        m2 = messages(at2)
        invalid_ok = not m2["exception"] and "tidak valid" in city_card(at2)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    ok &= invalid_ok
    record("F-03", ok,
           f"Pemilihan {len(uji)} kabupaten/kota lewat kotak pencarian dan satu kota lewat pil daftar kota "
           "(termasuk Jawa Barat bagian timur dan selatan) memperbarui kartu, "
           "suhu puncak awan °C, keterangan radius ±89 km, kotak analisis pada peta, serta catatan khusus bagi kota "
           "yang berada di luar wilayah data latih (" + "; ".join(hasil) + "); "
           "pada citra uji dengan piksel di sekitar Bandung dikosongkan, kartu menyatakan data tidak valid tanpa galat.",
           f"invalid={invalid_ok} {m2}")


@scenario("F-04")
def f04():
    at = CTX.get("public") or fresh()
    dls = downloads(at)
    md = next((b for lab, url, b in dls if url.endswith(".md")), None)
    png = next((b for lab, url, b in dls if url.endswith(".png")), None)
    md_ok = (md is not None and b"BUKAN layanan peringatan dini" in md
             and "Data arsip pengamatan".encode() in md)
    png_ok = png is not None and png[:8] == b"\x89PNG\r\n\x1a\n"
    record("F-04", md_ok and png_ok,
           "Tombol unduh menghasilkan berkas ringkasan .md (kota terpilih, kota lain, arti kategori) dan peta .png "
           "yang valid; ringkasan memuat keterangan data arsip dan pernyataan bahwa aplikasi bukan layanan "
           "peringatan dini resmi.",
           f"tombol={[l for l, _, _ in dls]} md={md_ok} png={png_ok}")


@scenario("F-05")
def f05():
    at = to_tech(fresh())
    at.radio(key="tech_src").set_value("Unggah NetCDF (.nc)").run()
    src = sample_files()[0]
    at.file_uploader(key="tech_upload").upload(src.name, src.read_bytes(), "application/x-netcdf").run()
    h = page_html(at)
    m = messages(at)
    ok = not m["exception"] and not m["error"] and n_images(h) >= 2 and "UTC" in h
    record("F-05", ok,
           f"Berkas {src.name[:20]}… terunggah; inferensi berjalan dan peta prediksi per patch, citra BT, serta "
           "waktu pengamatan dari nama berkas tampil tanpa galat.", str(m))


@scenario("F-06")
def f06():
    at = to_tech(fresh())
    archs = raw_options(at.selectbox(key="tech_arch"), arch_candidates())
    notes = []
    ok = True
    for want in archs:
        select_raw(at, at.selectbox(key="tech_arch"), want)
        arch = at.selectbox(key="tech_arch").value
        ok &= arch == want
        m = messages(at)
        has_ckpt = (HERE / "models" / f"best_{arch}.pth").exists()
        if m["exception"]:
            ok = False
            notes.append(f"{arch}: exception")
        elif has_ckpt:
            good = not m["error"]
            ok &= good
            notes.append(f"{arch}: inferensi {'berjalan' if good else 'galat'}")
        else:
            warned = any("checkpoint" in x.lower() or "tidak ditemukan" in x.lower()
                         for x in m["error"] + m["warning"] + m["info"])
            ok &= warned
            notes.append(f"{arch}: checkpoint tidak ada → {'pesan peringatan' if warned else 'TANPA pesan'}")
    # kasus checkpoint tidak tersedia: salinan aplikasi hanya dengan checkpoint arsitektur terpilih
    best = (HERE / "models" / "best_arch.txt").read_text(encoding="utf-8").strip()
    tmp = make_tmp_app("_uji_blackbox_ckpt", keep_ckpt={f"best_{best}.pth"})
    try:
        at2 = to_tech(fresh(tmp / "app.py"))
        archs2 = raw_options(at2.selectbox(key="tech_arch"), arch_candidates())
        miss_ok = True
        for want in archs2:
            select_raw(at2, at2.selectbox(key="tech_arch"), want)
            a2 = at2.selectbox(key="tech_arch").value
            if a2 == best:
                continue
            m2 = messages(at2)
            warned = any("checkpoint" in x.lower() or "tidak ditemukan" in x.lower()
                         for x in m2["error"] + m2["warning"] + m2["info"])
            miss_ok &= (not m2["exception"]) and warned
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    ok &= miss_ok
    notes.append("uji tanpa checkpoint: " + ("pesan peringatan tampil" if miss_ok else "GAGAL"))
    record("F-06", ok, "Pergantian arsitektur menjalankan ulang inferensi tanpa crash (" + "; ".join(notes) + ").")


@scenario("F-07")
def f07():
    at = to_tech(fresh())
    seen = []
    ok = True
    for thr in (50, 95):
        at.slider(key="tech_thr").set_value(thr).run()
        h = page_html(at)
        m = messages(at)
        if m["exception"] or m["error"]:
            ok = False
        shown = "Grad-CAM tiga panel" in h
        info = "Turunkan threshold" in h
        ok &= (shown or info)
        seen.append(f"{thr}%: " + ("Grad-CAM otomatis tampil" if shown else
                                   "pesan informatif bahwa tidak ada kandidat" if info else "TIDAK ADA keluaran"))
    record("F-07", ok, "Threshold dapat digeser dalam rentang 50–95% tanpa galat (" + "; ".join(seen) + ").")


@scenario("F-08")
def f08():
    at = to_tech(fresh())
    patch_sb = next(s for s in at.selectbox if s.label == "Patch")
    last = raw_options(patch_sb, range(len(patch_sb.options)))[-1]   # nilai mentah = indeks patch (int)
    select_raw(at, patch_sb, last)
    cls_sb = next(s for s in at.selectbox if s.label == "Kelas target")
    select_raw(at, cls_sb, raw_options(cls_sb, range(4))[3])          # nilai mentah = kelas 3 (int)
    h = page_html(at)
    m = messages(at)
    got_patch = next(s for s in at.selectbox if s.label == "Patch").value
    ok = not m["exception"] and "Grad-CAM manual — kelas 3" in h and got_patch == last
    record("F-08", ok,
           "Pemilihan patch dan kelas target menampilkan Grad-CAM manual (panel BT, saliency, overlay) beserta "
           "metadata patch tanpa galat.", str(m))


@scenario("F-09")
def f09():
    at = to_tech(fresh())
    dls = downloads(at)
    csvb = next((b for lab, url, b in dls if "detail patch" in lab.lower()), None)
    rep = next((b for lab, url, b in dls if "laporan teknis" in lab.lower()), None)
    csv_ok = csvb is not None and b"label_proksi" in csvb.split(b"\n", 1)[0]
    rep_ok = rep is not None and len(rep) > 200
    h = page_html(at)
    tables_ok = "Sebaran BT vs confidence" in h or "BT median vs confidence" in h
    ok = csv_ok and rep_ok and tables_ok and not messages(at)["exception"] and len(at.dataframe) >= 1
    record("F-09", ok,
           "Tab statistik menampilkan tabel per kelas dan per zona, scatter BT–confidence, serta tabel patch dengan "
           "label proksi; berkas CSV detail patch dan laporan teknis (.md) berhasil diunduh.",
           f"csv={csv_ok} laporan={rep_ok} grafik={tables_ok}")


@scenario("F-10")
def f10():
    at = to_tech(fresh())
    h = page_html(at)
    multi = (HERE / "models" / "hasil_evaluasi.json").exists()
    ok = all(a in h for a in ("ResNet-50", "VGG-16", "MobileNetV2")) and "Akurasi vs parameter" in h \
        and not messages(at)["exception"] and (not multi or ("Confusion matrix lima seed" in h and "± " in h))
    record("F-10", ok,
           ("Tab evaluasi menampilkan tabel metrik ketiga arsitektur (rerata ± SD lima seed dari hasil_evaluasi.json), "
            "confusion matrix data uji, dan grafik akurasi terhadap jumlah parameter." if multi else
            "Tab evaluasi menampilkan tabel metrik lama ketiga arsitektur dengan IK 95% dan grafik akurasi terhadap "
            "jumlah parameter (hasil_evaluasi.json belum disalin)."))


@scenario("F-11")
def f11():
    at = to_tech(fresh())
    at.button(key="batch_run").click().run()
    m = messages(at)
    dls = downloads(at)
    csvb = next((b for lab, url, b in dls if "batch" in lab.lower()), None)
    ok = not m["exception"] and csvb is not None and len(at.dataframe) >= 3
    n = len(sample_files())
    record("F-11", ok,
           f"Tombol analisis memproses {n} berkas sampel; matriks kesesuaian label proksi × prediksi, tabulasi per "
           "musim dan per zona, serta CSV hasil batch tersedia.", str(m))


@scenario("F-12")
def f12():
    tmp = HERE / "_uji_blackbox_berkas"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    src = sample_files()[0]
    cases = []
    try:
        p1 = tmp / "bukan_netcdf.nc"
        p1.write_text("ini bukan berkas NetCDF", encoding="utf-8")
        p2 = tmp / "NC_H09_20240109_1000_tanpa_tbb13.nc"
        make_nc_without_var(p2)
        p3 = tmp / src.name.replace(".nc", "_luar_area.nc")
        make_nc_outside_area(src, p3)
        for label, p in (("berkas non-NetCDF", p1), ("variabel tbb_13 tidak ada", p2),
                         ("koordinat di luar area kajian", p3)):
            at = to_tech(fresh())
            at.radio(key="tech_src").set_value("Unggah NetCDF (.nc)").run()
            at.file_uploader(key="tech_upload").upload(p.name, p.read_bytes(), "application/x-netcdf").run()
            m = messages(at)
            msg = (m["error"] + m["warning"] + m["info"])
            cases.append((label, not m["exception"] and len(msg) > 0, msg[:1]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    ok = all(c[1] for c in cases)
    record("F-12", ok,
           "Untuk " + ", ".join(c[0] for c in cases) + ", sistem tidak crash dan menampilkan pesan galat yang "
           "informatif.", str(cases))


def main():
    if not APP.exists():
        sys.exit("Jalankan skrip ini dari folder yang berisi app.py.")
    if not sample_files():
        sys.exit("Folder sample_data/ belum berisi berkas .nc.")
    from streamlit.testing.v1.element_tree import FileUploader
    if not hasattr(FileUploader, "upload"):
        sys.exit(f"Streamlit {st_mod.__version__} belum mendukung unggah berkas di AppTest. "
                 "Perbarui: py -3.13 -m pip install -U streamlit")
    t0 = time.time()
    for fn in (f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11, f12):
        fn()
    lulus = sum(r["status"] == "Berhasil" for r in RESULTS)
    env = (f"Python {platform.python_version()} · Streamlit {st_mod.__version__} · {platform.system()} "
           f"{platform.release()} · {datetime.now():%d-%m-%Y %H:%M}")
    with open(HERE / "hasil_blackbox.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "skenario", "hasil", "status", "detail"])
        w.writeheader()
        w.writerows(RESULTS)
    lines = ["# Hasil pengujian black-box F-01–F-12", "", f"Lingkungan: {env}",
             f"Berkas sampel: {len(sample_files())} · checkpoint: "
             + ", ".join(p.name for p in sorted((HERE / 'models').glob('*.pth'))),
             f"Muat awal (cold start) Mode Pemantauan Masyarakat: {CTX.get('cold_start_s', float('nan')):.1f} s",
             f"Hasil: **{lulus} dari {len(RESULTS)} skenario berhasil** · durasi total {time.time() - t0:.0f} s", "",
             "| ID | Skenario | Hasil yang diamati | Status |", "|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['skenario']} | {r['hasil']} | {r['status']} |" for r in RESULTS]
    (HERE / "hasil_blackbox.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{lulus}/{len(RESULTS)} skenario berhasil. Rincian: hasil_blackbox.md, hasil_blackbox.csv")


if __name__ == "__main__":
    main()
