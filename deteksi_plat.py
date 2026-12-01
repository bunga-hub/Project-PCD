
import cv2


def deteksi_plat(gambar, morphology):

    # Membuat salinan gambar asli
    gambar_hasil = gambar.copy()

    # Menghubungkan garis tepi menggunakan dilasi
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 3)
    )

    dilated = cv2.dilate(
        morphology,
        kernel,
        iterations=1
    )

    # Mencari kontur pada gambar
    contours, hierarchy = cv2.findContours(
        dilated,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    print("Jumlah kontur ditemukan:", len(contours))

    tinggi, lebar = gambar.shape[:2]

    kandidat = []

    # Menyeleksi setiap kontur
    for contour in contours:

        # Menghitung luas kontur
        area = cv2.contourArea(contour)

        # Mengambil bounding box
        x, y, w, h = cv2.boundingRect(contour)

        # Menghindari pembagian dengan nol
        if h == 0:
            continue

        # Menghitung rasio lebar dan tinggi
        rasio = w / float(h)

        # Menghitung luas kotak
        luas_kotak = w * h

        # Menghitung tingkat kepadatan kontur
        rectangularity = area / float(luas_kotak)

        # Seleksi berdasarkan ukuran dan bentuk
        if (
            area > 100
            and w > 30
            and h > 10
            and 2.0 <= rasio <= 6.0
            and rectangularity > 0.25
            and luas_kotak < (lebar * tinggi * 0.08)
        ):

            kandidat.append((x, y, w, h, area, rasio))

    print("Jumlah kandidat plat:", len(kandidat))

    # Mengurutkan kandidat berdasarkan luas kontur
    kandidat = sorted(
        kandidat,
        key=lambda item: item[4],
        reverse=True
    )

    # Menyimpan hasil cropping
    hasil_cropping = []

    for i, (x, y, w, h, area, rasio) in enumerate(kandidat):

        # Memberikan sedikit ruang di sekitar plat
        padding = 5

        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(lebar, x + w + padding)
        y2 = min(tinggi, y + h + padding)

        # Memotong area kandidat dari gambar asli
        crop = gambar[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        hasil_cropping.append({
            "gambar": crop,
            "koordinat": (x1, y1, x2, y2),
            "rasio": rasio,
            "area": area
        })

        # Menggambar kotak kandidat
        cv2.rectangle(
            gambar_hasil,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            gambar_hasil,
            f"Kandidat {i + 1}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

    # Mengembalikan hasil deteksi
    return gambar_hasil, hasil_cropping
