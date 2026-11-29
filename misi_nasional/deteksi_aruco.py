#!/usr/bin/env python3
"""
Modul DETEKSI ARUCO (kamera BAWAH).
====================================
File ini SENGAJA dipisah dari file misi utama supaya gampang diotak-atik
(ganti dictionary, ukuran marker, ID yang mau dipantau, dll) tanpa risiko
merusak file misi utama yang sudah teruji jalan baik.

Perilaku di misi utama (untuk referensi, LOGIKA DELAY ada di file misi,
bukan di sini):
    kalau deteksi_aruco(frame).terdeteksi == True
        -> drone diam (hold) selama DELAY_SETELAH_DETEKSI_S detik
        -> lanjut ke tahap misi berikutnya

Cara pakai di file misi utama:
    from deteksi_aruco import deteksi_aruco, DELAY_SETELAH_DETEKSI_S

    hasil = deteksi_aruco(frame_bawah)
    if hasil.terdeteksi:
        LOGGER.info(hasil.keterangan)
        mav.hold_for(DELAY_SETELAH_DETEKSI_S)   # diam 10 detik
        # lanjut ke state berikutnya...

Test mandiri (tanpa ROS/pymavlink), pakai webcam laptop:
    python3 deteksi_aruco.py
Test mandiri pakai gambar:
    python3 deteksi_aruco.py --gambar contoh.jpg
"""

import argparse
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np

# ============================================================
# KONFIGURASI (silakan diubah sesuai kebutuhan)
# ============================================================
ARUCO_DICT_ID = cv2.aruco.DICT_7X7_250   # sesuai marker yang dipakai di KRTI
UKURAN_MARKER_M = 0.30                    # ukuran sisi marker (meter), untuk referensi/estimasi jarak

# None -> SEMUA id ArUco yang kebaca dianggap valid (langsung delay).
# Kalau mau cuma ID tertentu yang memicu delay, isi contoh: [1, 2, 3, 4]
ID_YANG_DIPANTAU: Optional[List[int]] = None

# Delay diam di tempat setelah ArUco terdeteksi (detik). Dipakai oleh file misi utama.
DELAY_SETELAH_DETEKSI_S = 10.0

# Berapa frame berturut-turut minimal marker harus kebaca supaya dianggap
# "terdeteksi sungguhan" (mengurangi false-positive sekali kedip karena noise).
# Kalau tidak mau pakai fitur ini, set FRAME_KONSISTEN_MINIMAL = 1.
FRAME_KONSISTEN_MINIMAL = 1


@dataclass
class HasilDeteksiAruco:
    """Hasil deteksi ArUco (satu frame). Signature seragam dgn modul deteksi lain:
    .terdeteksi (bool), .keterangan (str), .frame_anotasi (np.ndarray), .info (dict)
    """
    terdeteksi: bool
    keterangan: str
    frame_anotasi: np.ndarray
    info: Dict = field(default_factory=dict)


def _buat_detector():
    """Buat objek detector ArUco, kompatibel dgn API baru (OpenCV >=4.7) & lama."""
    dictionary = None
    parameters = None
    try:
        # API baru (OpenCV 4.7+)
        dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
        parameters = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(dictionary, parameters)
        return ("baru", detector)
    except AttributeError:
        # API lama (OpenCV < 4.7)
        dictionary = cv2.aruco.Dictionary_get(ARUCO_DICT_ID)
        parameters = cv2.aruco.DetectorParameters_create()
        return ("lama", (dictionary, parameters))


_MODE_API, _DETECTOR_OBJ = _buat_detector()


def _deteksi_mentah(gray: np.ndarray):
    """Panggil cv2.aruco.detectMarkers, kompatibel API baru/lama."""
    if _MODE_API == "baru":
        corners, ids, rejected = _DETECTOR_OBJ.detectMarkers(gray)
    else:
        dictionary, parameters = _DETECTOR_OBJ
        corners, ids, rejected = cv2.aruco.detectMarkers(gray, dictionary, parameters=parameters)
    return corners, ids


def deteksi_aruco(frame_bgr: np.ndarray) -> HasilDeteksiAruco:
    """Deteksi marker ArUco 7x7_250 pada satu frame kamera bawah.

    Return HasilDeteksiAruco:
        terdeteksi     : True kalau ada marker valid (sesuai ID_YANG_DIPANTAU) kebaca
        keterangan     : teks status, mis. "ArUco ID 2 terdeteksi"
        frame_anotasi  : frame dgn kotak+ID digambar (buat ditampilkan di dashboard)
        info           : {
            "ids"      : list ID yang kebaca di frame ini,
            "pusat"    : {id: (cx, cy)} titik tengah tiap marker (pixel),
            "corners"  : corners mentah dari OpenCV (kalau perlu solvePnP dst)
        }
    """
    frame_anotasi = frame_bgr.copy()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    corners, ids = _deteksi_mentah(gray)

    info: Dict = {"ids": [], "pusat": {}, "corners": corners}

    if ids is None or len(ids) == 0:
        return HasilDeteksiAruco(False, "Tidak ada ArUco terdeteksi", frame_anotasi, info)

    ids_terbaca = [int(i) for i in ids.flatten()]
    info["ids"] = ids_terbaca

    # Gambar kotak & ID di frame anotasi (buat debug / dashboard)
    cv2.aruco.drawDetectedMarkers(frame_anotasi, corners, ids)
    for idx, marker_id in enumerate(ids_terbaca):
        pts = corners[idx][0]
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        info["pusat"][marker_id] = (cx, cy)
        cv2.circle(frame_anotasi, (int(cx), int(cy)), 5, (0, 255, 0), -1)

    # Saring sesuai ID yang dipantau (kalau None -> semua ID valid)
    if ID_YANG_DIPANTAU is None:
        id_valid = ids_terbaca
    else:
        id_valid = [i for i in ids_terbaca if i in ID_YANG_DIPANTAU]

    if not id_valid:
        return HasilDeteksiAruco(
            False,
            f"ArUco kebaca ({ids_terbaca}) tapi bukan ID yang dipantau",
            frame_anotasi,
            info,
        )

    keterangan = f"ArUco ID {id_valid} terdeteksi"
    return HasilDeteksiAruco(True, keterangan, frame_anotasi, info)


# ============================================================
# TEST MANDIRI (jalankan file ini langsung buat coba-coba tanpa ROS)
# ============================================================
def _main():
    parser = argparse.ArgumentParser(description="Test mandiri deteksi ArUco")
    parser.add_argument("--gambar", type=str, default=None, help="Path ke file gambar (opsional)")
    parser.add_argument("--kamera", type=int, default=0, help="Index webcam (default 0)")
    args = parser.parse_args()

    if args.gambar:
        frame = cv2.imread(args.gambar)
        if frame is None:
            print(f"Gagal membaca gambar: {args.gambar}")
            return
        hasil = deteksi_aruco(frame)
        print(hasil.keterangan, "| info:", hasil.info["ids"])
        cv2.imshow("Deteksi ArUco", hasil.frame_anotasi)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(args.kamera)
    if not cap.isOpened():
        print("Tidak bisa membuka webcam. Coba pakai --gambar path_ke_file.jpg")
        return

    print("Tekan 'q' untuk keluar.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        hasil = deteksi_aruco(frame)
        warna = (0, 255, 0) if hasil.terdeteksi else (0, 0, 255)
        cv2.putText(hasil.frame_anotasi, hasil.keterangan, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, warna, 2)
        cv2.imshow("Deteksi ArUco (tekan q keluar)", hasil.frame_anotasi)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    _main()
