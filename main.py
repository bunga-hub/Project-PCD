import os
import sys
import cv2
from ultralytics import YOLO
from ocr import baca_plat_dengan_detail


# =====================================
# 1. KONFIGURASI SISTEM
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "runs",
    "detect",
    "runs",
    "detect",
    "deteksi_pelanggaran_cpu",
    "weights",
    "best.pt",
)

VIDEO_PATH = os.path.join(BASE_DIR, "pnl 1.2.mp4")
OUTPUT_VIDEO_PATH = os.path.join(BASE_DIR, "hasil_deteksi_dengan_ocr.mp4")

# Parameter deteksi yang dapat diatur
CONF_TANPA_HELM = 0.65
CONF_PLAT = 0.15
IMG_SIZE = 640
DEVICE = "cpu"

# Nama kelas target pada model best.pt
KELAS_TANPA_HELM = "WithoutHelmet"
KELAS_PLAT = "Plate"

# Pengaturan tampilan & penyimpanan output
TAMPILKAN_JENDELA = True
SIMPAN_VIDEO = True


def cari_id_kelas(model, nama_kelas_target):
    """Mencari ID kelas pada model YOLO berdasarkan nama kelasnya."""
    for class_id, class_name in model.names.items():
        if class_name == nama_kelas_target:
            return class_id
    return None


def gambar_label(frame, teks, x, y, warna_bg, warna_teks=(255, 255, 255), skala=0.5):
    """Menggambar teks dengan latar belakang solid agar mudah dibaca di video."""
    (teks_w, teks_h), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, skala, 2)
    pos_y = max(y, teks_h + 10)
    cv2.rectangle(
        frame,
        (x, pos_y - teks_h - 6),
        (x + teks_w + 8, pos_y + 4),
        warna_bg,
        -1,
    )
    cv2.putText(
        frame,
        teks,
        (x + 4, pos_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        skala,
        warna_teks,
        2,
    )


def proses_video_pelanggaran_ocr(
    model_path=MODEL_PATH,
    video_path=VIDEO_PATH,
    output_path=OUTPUT_VIDEO_PATH,
    conf_helm=CONF_TANPA_HELM,
    conf_plat=CONF_PLAT,
    tampilkan=TAMPILKAN_JENDELA,
    simpan=SIMPAN_VIDEO,
):
    """
    Memproses video MP4:
    1. Mendeteksi pengendara tanpa helm (WithoutHelmet).
    2. Jika ada pelanggaran di frame, mendeteksi plat nomor (Plate)
       lalu membaca karakternya menggunakan EasyOCR (ocr.py).
    3. Jika tidak ada pelanggaran tanpa helm di frame, OCR tidak dijalankan.
    """
    if not os.path.exists(model_path):
        print(f"[ERROR] File model tidak ditemukan di: {model_path}")
        return False

    if not os.path.exists(video_path):
        print(f"[ERROR] File video tidak ditemukan di: {video_path}")
        return False

    print("Memuat model YOLO...")
    try:
        model = YOLO(model_path)
    except Exception as exc:
        print(f"[ERROR] Gagal memuat model YOLO: {exc}")
        return False

    id_tanpa_helm = cari_id_kelas(model, KELAS_TANPA_HELM)
    id_plat = cari_id_kelas(model, KELAS_PLAT)

    if id_tanpa_helm is None:
        print(f"[ERROR] Kelas '{KELAS_TANPA_HELM}' tidak ditemukan pada model.")
        return False
    if id_plat is None:
        print(f"[ERROR] Kelas '{KELAS_PLAT}' tidak ditemukan pada model.")
        return False

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Video gagal dibuka: {video_path}")
        return False

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video dibuka: {os.path.basename(video_path)}")
    print(f"Resolusi: {width} x {height} | FPS: {fps:.2f} | Total Frame: {total_frames}")
    print(
        f"Deteksi: {KELAS_TANPA_HELM} (conf>={conf_helm}) & "
        f"{KELAS_PLAT} (conf>={conf_plat}) + EasyOCR | imgsz={IMG_SIZE}"
    )

    writer = None
    if simpan:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if not writer.isOpened():
            print(f"[PERINGATAN] Gagal membuat file output video: {output_path}")
            writer = None

    frame_ke = 0
    total_pelanggaran = 0
    total_plat_terdeteksi = 0
    total_plat_terbaca = 0
    daftar_plat_unik = set()
    conf_min = min(conf_helm, conf_plat)

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Pemrosesan video selesai.")
                break

            frame_ke += 1
            frame_asli = frame.copy()

            hasil = model.predict(
                source=frame,
                conf=conf_min,
                imgsz=IMG_SIZE,
                classes=[id_tanpa_helm, id_plat],
                device=DEVICE,
                verbose=False,
            )

            daftar_pelanggar = []
            daftar_plat = []

            for result in hasil:
                if result.boxes is None:
                    continue

                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(width, x2)
                    y2 = min(height, y2)

                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])

                    if cls_id == id_tanpa_helm and conf >= conf_helm:
                        daftar_pelanggar.append((x1, y1, x2, y2, conf))
                    elif cls_id == id_plat and conf >= conf_plat:
                        # Abaikan kotak plat yang ukurannya tidak wajar (>45% lebar atau >35% tinggi frame)
                        pw, ph = x2 - x1, y2 - y1
                        if pw < 0.45 * width and ph < 0.35 * height:
                            daftar_plat.append((x1, y1, x2, y2, conf))

            # Gambar semua pelanggar tanpa helm
            for hx1, hy1, hx2, hy2, hconf in daftar_pelanggar:
                total_pelanggaran += 1
                warna_pelanggar = (0, 0, 255)
                cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), warna_pelanggar, 2)
                gambar_label(
                    frame,
                    f"PELANGGARAN: TANPA HELM ({hconf:.2f})",
                    hx1,
                    hy1 - 8,
                    warna_pelanggar,
                )

            # Jalankan OCR plat nomor HANYA jika ada pelanggaran tanpa helm di frame ini
            if daftar_pelanggar:
                for px1, py1, px2, py2, pconf in daftar_plat:
                    total_plat_terdeteksi += 1
                    crop_plat = frame_asli[py1:py2, px1:px2]

                    teks_plat, conf_ocr = baca_plat_dengan_detail(crop_plat)

                    if teks_plat:
                        total_plat_terbaca += 1
                        daftar_plat_unik.add(teks_plat)
                        warna_plat = (0, 180, 0)
                        label_plat = f"PLAT: {teks_plat} (OCR {conf_ocr:.2f})"
                    else:
                        warna_plat = (255, 140, 0)
                        label_plat = f"Plat Tidak Terbaca ({pconf:.2f})"

                    cv2.rectangle(frame, (px1, py1), (px2, py2), warna_plat, 2)
                    gambar_label(frame, label_plat, px1, py1 - 8, warna_plat)

            status_text = (
                f"Frame: {frame_ke}/{total_frames} | "
                f"Pelanggar: {len(daftar_pelanggar)} | "
                f"Plat di Frame: {len(daftar_plat) if daftar_pelanggar else 0}"
            )
            cv2.putText(
                frame,
                status_text,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255) if daftar_pelanggar else (200, 200, 200),
                2,
            )

            if writer is not None:
                writer.write(frame)

            if tampilkan:
                cv2.imshow("Deteksi Pelanggaran Tanpa Helm & OCR Plat", frame)
                
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Pemrosesan dihentikan oleh pengguna (tombol Q).")
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if tampilkan:
            cv2.destroyAllWindows()

    print(f"Total frame diproses: {frame_ke}")
    print(f"Total deteksi pelanggaran tanpa helm: {total_pelanggaran}")
    print(f"Total kandidat plat diproses OCR (saat ada pelanggaran): {total_plat_terdeteksi}")
    print(f"Total plat berhasil terbaca valid oleh EasyOCR: {total_plat_terbaca}")
    print(f"Daftar plat unik terbaca: {sorted(daftar_plat_unik)}")
    if simpan and writer is not None:
        print(f"Video hasil disimpan di: {output_path}")

    return True


if __name__ == "__main__":
    mode_tampil = "--no-display" not in sys.argv
    proses_video_pelanggaran_ocr(tampilkan=mode_tampil)
