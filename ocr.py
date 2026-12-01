import re
import cv2
import easyocr


# Inisialisasi EasyOCR Reader (Bahasa Indonesia & Inggris, mode CPU)
reader = easyocr.Reader(["id", "en"], gpu=False)

ALLOWLIST_PLAT = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
MIN_CONF_OCR = 0.25
MIN_PANJANG_PLAT = 4
MAX_PANJANG_PLAT = 10


def preprocessing_plat(gambar_plat):
    """
    Melakukan preprocessing OpenCV pada gambar crop plat nomor:
    1. Resize proporsional hanya jika gambar plat masih kecil.
    2. Konversi ke grayscale.
    3. Peningkatan kontras lokal menggunakan CLAHE.
    """
    tinggi, _ = gambar_plat.shape[:2]

    if tinggi < 50:
        skala = max(2.0, 90.0 / max(tinggi, 1))
        gambar_plat = cv2.resize(
            gambar_plat,
            None,
            fx=skala,
            fy=skala,
            interpolation=cv2.INTER_CUBIC,
        )

    gray = cv2.cvtColor(gambar_plat, cv2.COLOR_BGR2GRAY)

    # Tingkatkan kontras menggunakan CLAHE ringan
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    kontras = clahe.apply(gray)
    return kontras


def validasi_teks_plat(teks):
    """
    Menyaring hasil OCR agar tidak menampilkan teks palsu/noise.
    Plat nomor Indonesia umumnya memiliki panjang 4-10 karakter alfanumerik
    dan mengandung kombinasi huruf serta angka.
    """
    teks_bersih = re.sub(r"[^A-Z0-9]", "", teks.upper())

    if not (MIN_PANJANG_PLAT <= len(teks_bersih) <= MAX_PANJANG_PLAT):
        return ""

    ada_huruf = any(c.isalpha() for c in teks_bersih)
    ada_angka = any(c.isdigit() for c in teks_bersih)
    if not (ada_huruf and ada_angka):
        return ""

    return teks_bersih


def baca_plat_dengan_detail(gambar_plat, min_conf=MIN_CONF_OCR):
    """
    Membaca teks plat nomor menggunakan EasyOCR beserta rata-rata confidence-nya.
    Memfilter baris masa berlaku (di bagian bawah plat dengan tinggi huruf kecil)
    agar hanya nomor polisi utama yang terbaca.
    Mengembalikan tuple (teks_plat, rata_rata_conf). Jika tidak terbaca, ("", 0.0).
    """
    if gambar_plat is None or gambar_plat.size == 0:
        return "", 0.0

    tinggi, lebar = gambar_plat.shape[:2]
    if lebar < 15 or tinggi < 8:
        return "", 0.0

    citra_siap = preprocessing_plat(gambar_plat)
    tinggi_siap = citra_siap.shape[0]

    hasil_ocr = reader.readtext(
        citra_siap,
        detail=1,
        allowlist=ALLOWLIST_PLAT,
    )

    if not hasil_ocr:
        return "", 0.0

    # Hitung tinggi maksimum kotak teks untuk membedakan karakter utama vs tanggal kadaluarsa
    kandidat_kotak = []
    max_tinggi_teks = 0.0
    for item in hasil_ocr:
        if len(item) < 3:
            continue
        bbox, teks, conf = item[0], item[1].strip(), float(item[2])
        if conf < min_conf or not teks:
            continue
        ys = [pt[1] for pt in bbox]
        xs = [pt[0] for pt in bbox]
        tinggi_teks = max(ys) - min(ys)
        pusat_y = (min(ys) + max(ys)) / 2.0
        kiri_x = min(xs)
        max_tinggi_teks = max(max_tinggi_teks, tinggi_teks)
        kandidat_kotak.append((kiri_x, pusat_y, tinggi_teks, teks, conf))

    if not kandidat_kotak:
        return "", 0.0

    # Ambil hanya baris utama plat (tinggi >= 45% dari teks terbesar, dan tidak di pojok paling bawah)
    potongan_valid = []
    for kiri_x, pusat_y, tinggi_teks, teks, conf in sorted(kandidat_kotak, key=lambda x: x[0]):
        if tinggi_teks < 0.45 * max_tinggi_teks and pusat_y > 0.65 * tinggi_siap:
            continue
        potongan_valid.append((teks, conf))

    if not potongan_valid:
        return "", 0.0

    teks_gabungan = validasi_teks_plat("".join(t for t, _ in potongan_valid))
    if not teks_gabungan:
        return "", 0.0

    rata_conf = sum(c for _, c in potongan_valid) / len(potongan_valid)
    return teks_gabungan, rata_conf


def baca_plat(gambar_plat):
    """Membaca teks plat nomor dari gambar crop dan mengembalikan string yang valid."""
    teks, _ = baca_plat_dengan_detail(gambar_plat)
    return teks
