"""Deteksi uang kertas rupiah - YOLO11n, jalan di VS Code (CPU cukup).

Taruh file ini di folder UAS, sejajar dengan folder train/ valid/ test/ dan data.yaml.

    python train_yolo_cpu.py   Python: Select Interpreter       # latih + evaluasi + uji data test + export ONNX
    python train_yolo_cpu.py resume   # lanjutkan training yang terputus
    python train_yolo_cpu.py uji      # uji foto baru di folder foto_uji/
"""
import sys
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

# ---- atur di sini kalau training terlalu lama -------------------------------
EPOCHS = 30     # GPU boleh 100, CPU cukup 20-30
IMGSZ = 480     # GPU 640, CPU 416-480
BATCH = 8
# -----------------------------------------------------------------------------

BASE = Path(__file__).parent
SRC = BASE / "rupiah" if (BASE / "rupiah" / "data.yaml").exists() else BASE
RUNS = BASE / "runs"
NAME = "rupiah_yolo11n"
WEIGHTS = RUNS / NAME / "weights"
DEVICE = 0 if torch.cuda.is_available() else "cpu"


def siapkan_yaml():
    """Buat data_fixed.yaml dengan jalur absolut (jalur '../' bawaan Roboflow sering error)."""
    cfg = yaml.safe_load(open(SRC / "data.yaml", encoding="utf-8"))
    fixed = {
        "path": SRC.resolve().as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "names": cfg["names"],
    }
    if (SRC / "test" / "images").exists():
        fixed["test"] = "test/images"
    out = BASE / "data_fixed.yaml"
    yaml.safe_dump(fixed, open(out, "w", encoding="utf-8"), allow_unicode=True)
    print("Kelas:", cfg["names"])
    return str(out)


def prediksi(sumber, nama):
    best = YOLO(str(WEIGHTS / "best.pt"))
    best.predict(source=str(sumber), conf=0.4, imgsz=IMGSZ, device=DEVICE,
                 save=True, project=str(RUNS), name=nama, exist_ok=True)
    print(f"Hasil gambar ada di runs/{nama}/")


def selesai(data):
    best = YOLO(str(WEIGHTS / "best.pt"))
    m = best.val(data=data, imgsz=IMGSZ, workers=0, device=DEVICE)
    print("\n=== HASIL EVALUASI (data validation) ===")
    print(f"mAP@0.5   : {m.box.map50:.3f}")
    print(f"Precision : {m.box.mp:.3f}")
    print(f"Recall    : {m.box.mr:.3f}")
    if (SRC / "test" / "images").exists():
        prediksi(SRC / "test" / "images", "uji_test")
    try:
        best.export(format="onnx", imgsz=IMGSZ)
        print("ONNX tersimpan di", WEIGHTS / "best.onnx")
    except Exception as e:  # export bisa gagal kalau paket onnx belum terpasang
        print("Export ONNX gagal:", e)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "train"
    print("Device:", DEVICE)
    if mode == "uji":
        folder = BASE / "foto_uji"
        if not folder.exists() or not any(folder.iterdir()):
            print("Buat folder foto_uji dan isi dengan foto uang BARU (bukan dari dataset).")
            return
        prediksi(folder, "uji_baru")
        return

    data = siapkan_yaml()
    if mode == "resume":
        YOLO(str(WEIGHTS / "last.pt")).train(
            resume=True,
            data=data,
            project=str(RUNS),
            name=NAME,
            workers=0,
    )
    else:
        YOLO("yolo11n.pt").train(
            data=data, epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, patience=10,
            device=DEVICE, workers=0,        # workers=0 supaya aman di Windows
            project=str(RUNS), name=NAME, exist_ok=True,
        )
    selesai(data)


if __name__ == "__main__":  # wajib di Windows
    main()
