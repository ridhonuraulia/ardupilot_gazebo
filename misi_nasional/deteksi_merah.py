#!/usr/bin/env python3
"""
Modul DETEKSI KOTAK MERAH / MERAH MUDA (kamera BAWAH).
=======================================================
Dipisah dari file misi utama supaya gampang diotak-atik (ambang HSV,
luas minimal, dll) tanpa risiko merusak file misi utama yang sudah
teruji jalan baik.

Perilaku di misi utama (LOGIKA DELAY ada di file misi, bukan di sini):
    kalau deteksi_kotak_merah(frame).terdeteksi == True
        -> drone diam (hold) selama DELAY_SETELAH_DETEKSI_S detik
        -> lanjut ke tahap misi berikutnya

Cara pakai di file misi utama:
    from deteksi_merah import deteksi_kotak_merah, DELAY_SETELAH_DETEKSI_S

    hasil = deteksi_kotak_merah(frame_bawah)
    if hasil.terdeteksi:
        LOGGER.info(hasil.keterangan)
        mav.hold_for(DELAY_SETELAH_DETEKSI_S)   # diam 10 detik
        # lanjut ke state berikutnya...

Test mandiri pakai webcam:
    python3 deteksi_merah.py
Test mandiri pakai gambar:
    python3 deteksi_merah.py --gambar contoh.jpg
Mode TUNING HSV interaktif (pakai trackbar, buat cari ambang warna yang pas
di Gazebo/kondisi cahaya kamu):
    python3 deteksi_merah.py --tune
    python3 deteksi_merah.py --tune --gambar contoh.jpg
"""

import argparse
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

# ============================================================
# KONFIGURASI (silakan diubah sesuai kebutuhan)
# ============================================================
# Warna merah "membelit" di sekitar Hue=0/180 di ruang HSV OpenCV (H:0-179),
# jadi dipakai DUA rentang: dekat 0 dan dekat 180.
# Rentang MERAH MUDA (pink) biasanya saturasi lebih rendah / hue sedikit
# condong ke ungu (~160-179 juga, makanya overlap dgn rentang merah atas).
#
# Nilai ini sudah dilebarkan (broaden) karena render Gazebo cenderung
# warnanya pudar/muted dibanding warna asli. Silakan disesuaikan lagi
# pakai mode --tune kalau masih kurang pas.
MERAH_HSV_BAWAH_1 = np.array([0, 70, 60])       # batas bawah rentang merah dekat hue 0
MERAH_HSV_ATAS_1 = np.array([10, 255, 255])     # batas atas rentang merah dekat hue 0

MERAH_HSV_BAWAH_2 = np.array([160, 60, 60])     # batas bawah rentang merah/pink dekat hue 180
MERAH_HSV_ATAS_2 = np.array([179, 255, 255])    # batas atas rentang merah/pink dekat hue 180

MERAH_MIN_AREA_PX = 400          # luas kontur minimal (pixel^2) supaya dianggap valid, bukan noise
MERAH_KERNEL_MORFOLOGI = 5       # ukuran kernel morphology open/close (noise removal)

# Delay diam di tempat setelah kotak merah terdeteksi (detik). Dipakai file misi utama.
DELAY_SETELAH_DETEKSI_S = 10.0


@dataclass
class HasilDeteksiMerah:
    """Hasil deteksi kotak merah/merah muda (satu frame). Signature seragam:
    .terdeteksi (bool), .keterangan (str), .frame_anotasi (np.ndarray), .info (dict)
    """
    terdeteksi: bool
    keterangan: str
    frame_anotasi: np.ndarray
    info: Dict = field(default_factory=dict)


def _buat_mask_merah(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, MERAH_HSV_BAWAH_1, MERAH_HSV_ATAS_1)
    mask2 = cv2.inRange(hsv, MERAH_HSV_BAWAH_2, MERAH_HSV_ATAS_2)
    mask = cv2.bitwise_or(mask1, mask2)

    k = max(1, MERAH_KERNEL_MORFOLOGI)
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def deteksi_kotak_merah(frame_bgr: np.ndarray) -> HasilDeteksiMerah:
    """Deteksi kotak merah/merah muda pada satu frame kamera bawah.

    Return HasilDeteksiMerah:
        terdeteksi     : True kalau ada area merah/pink dgn luas >= MERAH_MIN_AREA_PX
        keterangan     : teks status
        frame_anotasi  : frame dgn kontur+kotak pembatas digambar
        info           : {
            "luas_px"  : luas kontur terbesar yang valid (pixel^2),
            "pusat"    : (cx, cy) titik tengah kontur terbesar (pixel), atau None
            "mask"     : mask biner hasil threshold HSV (buat debug)
        }
    """
    frame_anotasi = frame_bgr.copy()
    mask = _buat_mask_merah(frame_bgr)

    kontur, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    info: Dict = {"luas_px": 0.0, "pusat": None, "mask": mask}

    if not kontur:
        return HasilDeteksiMerah(False, "Tidak ada area merah/merah muda terdeteksi", frame_anotasi, info)

    kontur_terbesar = max(kontur, key=cv2.contourArea)
    luas = cv2.contourArea(kontur_terbesar)
    info["luas_px"] = float(luas)

    if luas < MERAH_MIN_AREA_PX:
        return HasilDeteksiMerah(
            False, f"Area merah terlalu kecil ({luas:.0f} px, minimal {MERAH_MIN_AREA_PX})",
            frame_anotasi, info,
        )

    x, y, w, h = cv2.boundingRect(kontur_terbesar)
    cx, cy = x + w / 2.0, y + h / 2.0
    info["pusat"] = (float(cx), float(cy))

    cv2.drawContours(frame_anotasi, [kontur_terbesar], -1, (0, 255, 0), 2)
    cv2.rectangle(frame_anotasi, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.circle(frame_anotasi, (int(cx), int(cy)), 5, (0, 255, 255), -1)

    keterangan = f"Kotak merah/merah muda terdeteksi (luas {luas:.0f} px)"
    return HasilDeteksiMerah(True, keterangan, frame_anotasi, info)


# ============================================================
# TEST MANDIRI + MODE TUNING HSV INTERAKTIF
# ============================================================
def _nop(_x):
    pass


def _jalankan_tuning(sumber_gambar_statis: Optional[np.ndarray], kamera_index: int):
    """Buka window dgn trackbar buat cari nilai HSV yang pas secara live.
    Tekan 'p' buat print nilai HSV sekarang (tinggal copy ke MERAH_HSV_*),
    tekan 'q' buat keluar.
    """
    global MERAH_HSV_BAWAH_1, MERAH_HSV_ATAS_1, MERAH_HSV_BAWAH_2, MERAH_HSV_ATAS_2

    cv2.namedWindow("Tuning HSV Merah")
    cv2.createTrackbar("H1_min", "Tuning HSV Merah", int(MERAH_HSV_BAWAH_1[0]), 179, _nop)
    cv2.createTrackbar("H1_max", "Tuning HSV Merah", int(MERAH_HSV_ATAS_1[0]), 179, _nop)
    cv2.createTrackbar("H2_min", "Tuning HSV Merah", int(MERAH_HSV_BAWAH_2[0]), 179, _nop)
    cv2.createTrackbar("H2_max", "Tuning HSV Merah", int(MERAH_HSV_ATAS_2[0]), 179, _nop)
    cv2.createTrackbar("S_min", "Tuning HSV Merah", int(MERAH_HSV_BAWAH_1[1]), 255, _nop)
    cv2.createTrackbar("V_min", "Tuning HSV Merah", int(MERAH_HSV_BAWAH_1[2]), 255, _nop)

    cap = None
    if sumber_gambar_statis is None:
        cap = cv2.VideoCapture(kamera_index)
        if not cap.isOpened():
            print("Tidak bisa membuka webcam. Coba pakai --gambar path_ke_file.jpg")
            return

    print("Geser trackbar sampai mask pas. Tekan 'p' buat print nilai, 'q' buat keluar.")
    while True:
        if sumber_gambar_statis is not None:
            frame = sumber_gambar_statis.copy()
        else:
            ok, frame = cap.read()
            if not ok:
                break

        h1min = cv2.getTrackbarPos("H1_min", "Tuning HSV Merah")
        h1max = cv2.getTrackbarPos("H1_max", "Tuning HSV Merah")
        h2min = cv2.getTrackbarPos("H2_min", "Tuning HSV Merah")
        h2max = cv2.getTrackbarPos("H2_max", "Tuning HSV Merah")
        smin = cv2.getTrackbarPos("S_min", "Tuning HSV Merah")
        vmin = cv2.getTrackbarPos("V_min", "Tuning HSV Merah")

        MERAH_HSV_BAWAH_1 = np.array([h1min, smin, vmin])
        MERAH_HSV_ATAS_1 = np.array([h1max, 255, 255])
        MERAH_HSV_BAWAH_2 = np.array([h2min, smin, vmin])
        MERAH_HSV_ATAS_2 = np.array([h2max, 255, 255])

        hasil = deteksi_kotak_merah(frame)
        cv2.imshow("Tuning HSV Merah", hasil.frame_anotasi)
        cv2.imshow("Mask", hasil.info["mask"])

        tombol = cv2.waitKey(30) & 0xFF
        if tombol == ord("q"):
            break
        elif tombol == ord("p"):
            print("MERAH_HSV_BAWAH_1 =", MERAH_HSV_BAWAH_1.tolist())
            print("MERAH_HSV_ATAS_1  =", MERAH_HSV_ATAS_1.tolist())
            print("MERAH_HSV_BAWAH_2 =", MERAH_HSV_BAWAH_2.tolist())
            print("MERAH_HSV_ATAS_2  =", MERAH_HSV_ATAS_2.tolist())

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


def _main():
    parser = argparse.ArgumentParser(description="Test mandiri deteksi kotak merah/merah muda")
    parser.add_argument("--gambar", type=str, default=None, help="Path ke file gambar (opsional)")
    parser.add_argument("--kamera", type=int, default=0, help="Index webcam (default 0)")
    parser.add_argument("--tune", action="store_true", help="Mode tuning HSV interaktif (trackbar)")
    args = parser.parse_args()

    frame_statis = None
    if args.gambar:
        frame_statis = cv2.imread(args.gambar)
        if frame_statis is None:
            print(f"Gagal membaca gambar: {args.gambar}")
            return

    if args.tune:
        _jalankan_tuning(frame_statis, args.kamera)
        return

    if frame_statis is not None:
        hasil = deteksi_kotak_merah(frame_statis)
        print(hasil.keterangan)
        cv2.imshow("Deteksi Merah", hasil.frame_anotasi)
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
        hasil = deteksi_kotak_merah(frame)
        warna = (0, 255, 0) if hasil.terdeteksi else (0, 0, 255)
        cv2.putText(hasil.frame_anotasi, hasil.keterangan, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, warna, 2)
        cv2.imshow("Deteksi Merah (tekan q keluar)", hasil.frame_anotasi)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    _main()
