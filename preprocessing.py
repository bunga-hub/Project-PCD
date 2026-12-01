
import cv2


def proses_preprocessing(gambar):

    # Memastikan gambar berhasil dibaca
    if gambar is None:
        print("Gambar tidak ditemukan!")
        return None

    # =====================================
    # 1. GRAYSCALE
    # =====================================

    gray = cv2.cvtColor(
        gambar,
        cv2.COLOR_BGR2GRAY
    )

    # =====================================
    # 2. GAUSSIAN BLUR
    # =====================================

    blur = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # =====================================
    # 3. CANNY EDGE DETECTION
    # =====================================

    edges = cv2.Canny(
        blur,
        50,
        150
    )

    # =====================================
    # 4. MORPHOLOGICAL CLOSING
    # =====================================

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (3, 3)
    )

    morphology = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel
    )

    # =====================================
    # 5. MENGEMBALIKAN HASIL
    # =====================================

    hasil = {
        "gray": gray,
        "blur": blur,
        "edges": edges,
        "morphology": morphology
    }

    return hasil
