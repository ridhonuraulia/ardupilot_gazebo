#!/usr/bin/env python3
"""
Modul DETEKSI KOTAK BIRU (dipakai di DUA kamera: DEPAN buat cari sambil
muter/scan, dan BAWAH buat centering presisi + landing).
==============================================================================
Dipisah dari file misi utama, pola sama persis dengan deteksi_merah.py &
deteksi_terowongan_kuning.py, supaya gampang diotak-atik (ambang HSV, luas
minimal, dll) tanpa risiko merusak file misi utama.

BEDA dgn deteksi_merah.py: modul ini SEKALIAN menghitung offset_x/y_normalized
(seperti deteksi_terowongan_kuning.py), karena kotak biru dipakai buat DUA
keperluan:
    1. PENCARIAN (kamera depan, sambil drone berputar/scan) -> cukup tahu
       .terdeteksi saja.
    2. CENTERING + LANDING (kamera bawah) -> perlu offset_x_normalized /
       offset_y_normalized buat proportional visual servoing (dorong drone
       pelan-pelan sampai kotak biru pas di tengah frame, baru turun).

Cara pakai di file misi utama:
    from deteksi_biru import deteksi_kotak_biru

    # --- mode pencarian (kamera depan) ---
    hasil = deteksi_kotak_biru(frame_depan)
    if hasil.terdeteksi:
        LOGGER.info(hasil.keterangan)
        # hentikan putaran, lanjut mode approach...

    # --- mode centering/landing (kamera bawah) ---
    hasil = deteksi_kotak_biru(frame_bawah)
    if hasil.terdeteksi:
        offset_x = hasil.info["offset_x_normalized"]   # -1..+1, 0 = tengah
        offset_y = hasil.info["offset_y_normalized"]
        vy = offset_x * KECEPATAN_KOREKSI_MAX
        vx = -offset_y * KECEPATAN_KOREKSI_MAX   # sumbu y frame kebalik arah maju
        # kirim vx,vy kecil buat menggeser drone sampai pas di tengah, baru turun

Test mandiri pakai webcam:
    python3 deteksi_biru.py
Test mandiri pakai gambar:
    python3 deteksi_biru.py --gambar contoh.jpg
Mode TUNING HSV interaktif (trackbar):
    python3 deteksi_biru.py --tune
    python3 deteksi_biru.py --tune --gambar contoh.jpg
"""

import argparse
from dataclasses import dataclass, field
from typing import Dict, Optional

import cv2
import numpy as np

# ============================================================
# KONFIGURASI (silakan diubah sesuai kebutuhan)
# ============================================================
# Rentang HSV biru. Seperti modul merah/kuning, nilai ini dilebarkan
# (broaden) karena render Gazebo cenderung pudar/muted dibanding warna
# asli. Sesuaikan lagi pakai --tune kalau perlu.
BIRU_HSV_BAWAH = np.array([95, 60, 60])
BIRU_HSV_ATAS = np.array([130, 255, 255])

BIRU_MIN_AREA_PX = 400          # luas kontur minimal (pixel^2) supaya dianggap valid, bukan noise
BIRU_KERNEL_MORFOLOGI = 5       # ukuran kernel morphology open/close (noise removal)

# Delay diam di tempat setelah kotak biru terdeteksi (detik), kalau file
# misi utama mau pakai pola hold-seperti-ArUco/merah. Opsional dipakai.
DELAY_SETELAH_DETEKSI_S = 5.0


@dataclass
class HasilDeteksiBiru:
    """Hasil deteksi kotak biru (satu frame). Signature seragam dgn modul lain:
    .terdeteksi (bool), .keterangan (str), .frame_anotasi (np.ndarray), .info (dict)
    """
    terdeteksi: bool
    keterangan: str
    frame_anotasi: np.ndarray
    info: Dict = field(default_factory=dict)


def _buat_mask_biru(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BIRU_HSV_BAWAH, BIRU_HSV_ATAS)

    k = max(1, BIRU_KERNEL_MORFOLOGI)
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def deteksi_kotak_biru(frame_bgr: np.ndarray) -> HasilDeteksiBiru:
    """Deteksi kotak biru pada satu frame (bisa kamera depan ATAU bawah,
    fungsi sama, cuma beda konteks pemakaian di misi utama).

    Return HasilDeteksiBiru:
        terdeteksi     : True kalau ada area biru dgn luas >= BIRU_MIN_AREA_PX
        keterangan     : teks status
        frame_anotasi  : frame dgn kontur+kotak pembatas+garis tengah digambar
        info           : {
            "luas_px"              : luas kontur terbesar yang valid (pixel^2),
            "pusat_px"             : (cx, cy) titik tengah kontur terbesar (pixel), atau None
            "offset_x_normalized"  : -1.0 (kiri frame) .. 0.0 (tengah) .. +1.0 (kanan frame)
            "offset_y_normalized"  : -1.0 (atas frame) .. 0.0 (tengah) .. +1.0 (bawah frame)
            "mask"                 : mask biner hasil threshold HSV (buat debug)
        }
    """
    frame_anotasi = frame_bgr.copy()
    tinggi, lebar = frame_bgr.shape[:2]
    tengah_x, tengah_y = lebar / 2.0, tinggi / 2.0

    mask = _buat_mask_biru(frame_bgr)
    kontur, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    info: Dict = {
        "luas_px": 0.0,
        "pusat_px": None,
        "offset_x_normalized": 0.0,
        "offset_y_normalized": 0.0,
        "mask": mask,
    }

    # Garis tengah frame (referensi visual buat debug/centering)
    cv2.line(frame_anotasi, (int(tengah_x), 0), (int(tengah_x), tinggi), (255, 255, 0), 1)
    cv2.line(frame_anotasi, (0, int(tengah_y)), (lebar, int(tengah_y)), (255, 255, 0), 1)

    if not kontur:
        return HasilDeteksiBiru(False, "Tidak ada area biru terdeteksi", frame_anotasi, info)

    kontur_terbesar = max(kontur, key=cv2.contourArea)
    luas = cv2.contourArea(kontur_terbesar)
    info["luas_px"] = float(luas)

    if luas < BIRU_MIN_AREA_PX:
        return HasilDeteksiBiru(
            False, f"Area biru terlalu kecil ({luas:.0f} px, minimal {BIRU_MIN_AREA_PX})",
            frame_anotasi, info,
        )

    x, y, w, h = cv2.boundingRect(kontur_terbesar)
    cx, cy = x + w / 2.0, y + h / 2.0
    info["pusat_px"] = (float(cx), float(cy))

    offset_x_normalized = (cx - tengah_x) / (lebar / 2.0)
    offset_y_normalized = (cy - tengah_y) / (tinggi / 2.0)
    info["offset_x_normalized"] = float(np.clip(offset_x_normalized, -1.0, 1.0))
    info["offset_y_normalized"] = float(np.clip(offset_y_normalized, -1.0, 1.0))

    cv2.drawContours(frame_anotasi, [kontur_terbesar], -1, (255, 0, 0), 2)
    cv2.rectangle(frame_anotasi, (x, y), (x + w, y + h), (255, 0, 0), 2)
    cv2.circle(frame_anotasi, (int(cx), int(cy)), 5, (255, 255, 0), -1)
    cv2.line(frame_anotasi, (int(tengah_x), int(tengah_y)), (int(cx), int(cy)), (255, 0, 255), 2)

    keterangan = f"Kotak biru terdeteksi (luas {luas:.0f} px, offset_x={info['offset_x_normalized']:+.2f})"
    return HasilDeteksiBiru(True, keterangan, frame_anotasi, info)


# ============================================================
# TEST MANDIRI + MODE TUNING HSV INTERAKTIF
# ============================================================
def _nop(_x):
    pass


def _jalankan_tuning(sumber_gambar_statis: Optional[np.ndarray], kamera_index: int):
    """Buka window dgn trackbar buat cari nilai HSV biru yang pas secara live.
    Tekan 'p' buat print nilai HSV sekarang (tinggal copy ke BIRU_HSV_*),
    tekan 'q' buat keluar.
    """
    global BIRU_HSV_BAWAH, BIRU_HSV_ATAS

    cv2.namedWindow("Tuning HSV Biru")
    cv2.createTrackbar("H_min", "Tuning HSV Biru", int(BIRU_HSV_BAWAH[0]), 179, _nop)
    cv2.createTrackbar("H_max", "Tuning HSV Biru", int(BIRU_HSV_ATAS[0]), 179, _nop)
    cv2.createTrackbar("S_min", "Tuning HSV Biru", int(BIRU_HSV_BAWAH[1]), 255, _nop)
    cv2.createTrackbar("V_min", "Tuning HSV Biru", int(BIRU_HSV_BAWAH[2]), 255, _nop)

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

        hmin = cv2.getTrackbarPos("H_min", "Tuning HSV Biru")
        hmax = cv2.getTrackbarPos("H_max", "Tuning HSV Biru")
        smin = cv2.getTrackbarPos("S_min", "Tuning HSV Biru")
        vmin = cv2.getTrackbarPos("V_min", "Tuning HSV Biru")

        BIRU_HSV_BAWAH = np.array([hmin, smin, vmin])
        BIRU_HSV_ATAS = np.array([hmax, 255, 255])

        hasil = deteksi_kotak_biru(frame)
        cv2.imshow("Tuning HSV Biru", hasil.frame_anotasi)
        cv2.imshow("Mask", hasil.info["mask"])

        tombol = cv2.waitKey(30) & 0xFF
        if tombol == ord("q"):
            break
        elif tombol == ord("p"):
            print("BIRU_HSV_BAWAH =", BIRU_HSV_BAWAH.tolist())
            print("BIRU_HSV_ATAS  =", BIRU_HSV_ATAS.tolist())

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


def _main():
    parser = argparse.ArgumentParser(description="Test mandiri deteksi kotak biru")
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
        hasil = deteksi_kotak_biru(frame_statis)
        print(hasil.keterangan)
        cv2.imshow("Deteksi Biru", hasil.frame_anotasi)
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
        hasil = deteksi_kotak_biru(frame)
        warna = (255, 0, 0) if hasil.terdeteksi else (0, 0, 255)
        cv2.putText(hasil.frame_anotasi, hasil.keterangan, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, warna, 2)
        cv2.imshow("Deteksi Biru (tekan q keluar)", hasil.frame_anotasi)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    _main()
