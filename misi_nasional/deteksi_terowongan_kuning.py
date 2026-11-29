#!/usr/bin/env python3
"""
Modul DETEKSI TEROWONGAN KUNING (kamera DEPAN).
=================================================
Dipisah dari file misi utama supaya gampang diotak-atik (ambang HSV,
luas minimal lubang, dll) tanpa risiko merusak file misi utama yang
sudah teruji jalan baik.

PENTING - Pembeda terowongan vs kotak kuning solid (decoy):
    Di dalam misi ada BANYAK kotak kuning. Kita HANYA boleh mengunci ke
    kuning yang punya LUBANG di tengahnya (terowongan asli, drone bisa
    lewat), BUKAN kuning solid/padat (itu cuma dekorasi/penghalang).

    Caranya: cari kontur kuning pakai cv2.findContours mode RETR_CCOMP.
    Mode ini menghasilkan HIERARKI 2 level:
      - kontur level luar (bingkai kuning)
      - kontur "anak" di dalamnya kalau ada area TIDAK-kuning terkurung
        di tengah (artinya itu LUBANG, bukan blok padat).
    Kalau bingkai kuning TIDAK punya anak -> itu kuning SOLID -> diabaikan.
    Kalau bingkai kuning PUNYA anak yang cukup besar -> itu LUBANG
    terowongan -> itu yang jadi target centering.

Perilaku di misi utama (LOGIKA GERAK/STRAFE ada di file misi, bukan di sini):
    hasil = deteksi_terowongan_kuning(frame_depan)
    kalau hasil.terdeteksi:
        # info["offset_x_normalized"]: -1.0 (lubang di ujung kiri frame)
        #                               0.0 (lubang pas di tengah, LURUS)
        #                              +1.0 (lubang di ujung kanan frame)
        # kalikan dgn kecepatan geser (vy) buat menggeser drone ke tengah lubang
        vy = offset_x_normalized * KECEPATAN_GESER_MAX
        mav.send_velocity_yawrate(vx_maju, vy, 0.0, 0.0)

Cara pakai di file misi utama:
    from deteksi_terowongan_kuning import deteksi_terowongan_kuning

    hasil = deteksi_terowongan_kuning(frame_depan)
    if hasil.terdeteksi:
        offset = hasil.info["offset_x_normalized"]
        # offset ~ 0 -> drone sudah center dgn lubang, boleh maju lurus
        # offset < 0 -> lubang ada di kiri frame -> geser kiri (vy negatif, sesuai konvensi body-frame)
        # offset > 0 -> lubang ada di kanan frame -> geser kanan (vy positif)

Test mandiri pakai webcam:
    python3 deteksi_terowongan_kuning.py
Test mandiri pakai gambar:
    python3 deteksi_terowongan_kuning.py --gambar contoh.jpg
Mode TUNING HSV interaktif (trackbar):
    python3 deteksi_terowongan_kuning.py --tune
    python3 deteksi_terowongan_kuning.py --tune --gambar contoh.jpg
"""

import argparse
from dataclasses import dataclass, field
from typing import Dict, Optional

import cv2
import numpy as np

# ============================================================
# KONFIGURASI (silakan diubah sesuai kebutuhan)
# ============================================================
# Rentang HSV kuning. Sudah dilebarkan (broaden) karena render Gazebo
# cenderung pudar/muted dibanding warna asli. Sesuaikan lagi pakai --tune
# kalau perlu.
KUNING_HSV_BAWAH = np.array([15, 60, 60])
KUNING_HSV_ATAS = np.array([40, 255, 255])

KUNING_KERNEL_MORFOLOGI = 5     # ukuran kernel morphology open/close (noise removal)

# Luas minimal BINGKAI kuning (pixel^2) supaya dianggap kandidat terowongan,
# bukan noise kecil / kuning jauh di background.
BINGKAI_MIN_AREA_PX = 1500

# Luas minimal LUBANG di tengah bingkai (pixel^2) supaya dianggap lubang
# sungguhan (terowongan bisa dilewati), bukan celah kecil/noise.
LUBANG_MIN_AREA_PX = 400

# Rasio minimal (luas_lubang / luas_bingkai). Terowongan asli biasanya
# proporsi lubangnya cukup besar dibanding bingkainya. Naikkan nilai ini
# kalau masih ada bingkai kuning solid yang salah kedeteksi sebagai lubang.
RASIO_LUBANG_MINIMAL = 0.05


@dataclass
class HasilDeteksiTerowongan:
    """Hasil deteksi terowongan kuning (satu frame). Signature seragam:
    .terdeteksi (bool), .keterangan (str), .frame_anotasi (np.ndarray), .info (dict)
    """
    terdeteksi: bool
    keterangan: str
    frame_anotasi: np.ndarray
    info: Dict = field(default_factory=dict)


def _buat_mask_kuning(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, KUNING_HSV_BAWAH, KUNING_HSV_ATAS)

    k = max(1, KUNING_KERNEL_MORFOLOGI)
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def deteksi_terowongan_kuning(frame_bgr: np.ndarray) -> HasilDeteksiTerowongan:
    """Deteksi terowongan kuning BERLUBANG (bukan kuning solid) pada satu
    frame kamera depan, lalu hitung offset horizontal lubang dari tengah
    frame untuk keperluan centering.

    Return HasilDeteksiTerowongan:
        terdeteksi     : True kalau ada bingkai kuning DENGAN lubang valid di tengahnya
        keterangan     : teks status
        frame_anotasi  : frame dgn bingkai (hijau) & lubang (kuning) + garis tengah digambar.
                         Bingkai kuning SOLID yang ditolak digambar merah (buat debug).
        info           : {
            "offset_x_normalized" : -1.0 s/d +1.0, 0 = lubang pas di tengah frame,
                                     negatif = lubang di kiri, positif = lubang di kanan,
            "offset_y_normalized" : sama tapi untuk sumbu vertikal (kalau perlu naik/turun),
            "luas_lubang_px"      : luas lubang terpilih (pixel^2),
            "luas_bingkai_px"     : luas bingkai kuning terpilih (pixel^2),
            "pusat_lubang_px"     : (cx, cy) titik tengah lubang (pixel),
            "mask"                : mask biner hasil threshold HSV kuning (buat debug)
        }
    """
    frame_anotasi = frame_bgr.copy()
    tinggi, lebar = frame_bgr.shape[:2]
    tengah_x, tengah_y = lebar / 2.0, tinggi / 2.0

    mask = _buat_mask_kuning(frame_bgr)
    kontur, hierarki = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    info: Dict = {
        "offset_x_normalized": 0.0,
        "offset_y_normalized": 0.0,
        "luas_lubang_px": 0.0,
        "luas_bingkai_px": 0.0,
        "pusat_lubang_px": None,
        "mask": mask,
    }

    # Gambar garis tengah frame (referensi visual buat debug)
    cv2.line(frame_anotasi, (int(tengah_x), 0), (int(tengah_x), tinggi), (255, 255, 0), 1)
    cv2.line(frame_anotasi, (0, int(tengah_y)), (lebar, int(tengah_y)), (255, 255, 0), 1)

    if hierarki is None or not kontur:
        return HasilDeteksiTerowongan(False, "Tidak ada kuning terdeteksi", frame_anotasi, info)

    hierarki = hierarki[0]  # bentuk (N, 4): [next, prev, first_child, parent]

    kandidat_terbaik = None  # (luas_lubang, idx_bingkai, idx_lubang, luas_bingkai)

    for idx_bingkai, h in enumerate(hierarki):
        idx_child = h[2]
        idx_parent = h[3]

        # Kita cuma mau kontur LEVEL LUAR (bukan anak dari kontur lain) sebagai kandidat bingkai
        if idx_parent != -1:
            continue

        luas_bingkai = cv2.contourArea(kontur[idx_bingkai])
        if luas_bingkai < BINGKAI_MIN_AREA_PX:
            continue

        if idx_child == -1:
            # Bingkai kuning TANPA anak = KUNING SOLID -> tolak, gambar merah buat debug
            cv2.drawContours(frame_anotasi, [kontur[idx_bingkai]], -1, (0, 0, 255), 2)
            continue

        # Ambil anak terbesar sebagai kandidat lubang (bisa ada lebih dari satu anak/noise)
        idx_lubang_terbesar = idx_child
        luas_lubang_terbesar = cv2.contourArea(kontur[idx_child])
        idx_lanjut = hierarki[idx_child][0]  # next sibling
        while idx_lanjut != -1:
            luas_ini = cv2.contourArea(kontur[idx_lanjut])
            if luas_ini > luas_lubang_terbesar:
                luas_lubang_terbesar = luas_ini
                idx_lubang_terbesar = idx_lanjut
            idx_lanjut = hierarki[idx_lanjut][0]

        rasio = luas_lubang_terbesar / max(luas_bingkai, 1e-6)

        if luas_lubang_terbesar < LUBANG_MIN_AREA_PX or rasio < RASIO_LUBANG_MINIMAL:
            # Lubang ada tapi kekecilan/noise -> anggap kuning solid, tolak
            cv2.drawContours(frame_anotasi, [kontur[idx_bingkai]], -1, (0, 0, 255), 2)
            continue

        # Kandidat valid: bingkai kuning DENGAN lubang cukup besar di tengahnya
        if kandidat_terbaik is None or luas_lubang_terbesar > kandidat_terbaik[0]:
            kandidat_terbaik = (luas_lubang_terbesar, idx_bingkai, idx_lubang_terbesar, luas_bingkai)

    if kandidat_terbaik is None:
        return HasilDeteksiTerowongan(
            False, "Kuning terdeteksi tapi tidak ada yang berlubang (kemungkinan kuning solid)",
            frame_anotasi, info,
        )

    luas_lubang, idx_bingkai, idx_lubang, luas_bingkai = kandidat_terbaik

    # Gambar bingkai terpilih (hijau) & lubang terpilih (kuning cerah)
    cv2.drawContours(frame_anotasi, [kontur[idx_bingkai]], -1, (0, 255, 0), 2)
    cv2.drawContours(frame_anotasi, [kontur[idx_lubang]], -1, (0, 255, 255), 2)

    M = cv2.moments(kontur[idx_lubang])
    if M["m00"] == 0:
        return HasilDeteksiTerowongan(False, "Lubang terdeteksi tapi gagal hitung titik tengah", frame_anotasi, info)

    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]

    offset_x_normalized = (cx - tengah_x) / (lebar / 2.0)
    offset_y_normalized = (cy - tengah_y) / (tinggi / 2.0)
    offset_x_normalized = float(np.clip(offset_x_normalized, -1.0, 1.0))
    offset_y_normalized = float(np.clip(offset_y_normalized, -1.0, 1.0))

    info.update({
        "offset_x_normalized": offset_x_normalized,
        "offset_y_normalized": offset_y_normalized,
        "luas_lubang_px": float(luas_lubang),
        "luas_bingkai_px": float(luas_bingkai),
        "pusat_lubang_px": (float(cx), float(cy)),
    })

    cv2.circle(frame_anotasi, (int(cx), int(cy)), 6, (0, 255, 255), -1)
    cv2.line(frame_anotasi, (int(tengah_x), int(tengah_y)), (int(cx), int(cy)), (255, 0, 255), 2)

    keterangan = f"Terowongan berlubang terdeteksi, offset_x={offset_x_normalized:+.2f}"
    return HasilDeteksiTerowongan(True, keterangan, frame_anotasi, info)


# ============================================================
# TEST MANDIRI + MODE TUNING HSV INTERAKTIF
# ============================================================
def _nop(_x):
    pass


def _jalankan_tuning(sumber_gambar_statis: Optional[np.ndarray], kamera_index: int):
    """Buka window dgn trackbar buat cari nilai HSV kuning yang pas secara live.
    Bingkai HIJAU = terowongan valid (berlubang), MERAH = kuning solid (ditolak).
    Tekan 'p' buat print nilai HSV sekarang, 'q' buat keluar.
    """
    global KUNING_HSV_BAWAH, KUNING_HSV_ATAS

    cv2.namedWindow("Tuning HSV Kuning")
    cv2.createTrackbar("H_min", "Tuning HSV Kuning", int(KUNING_HSV_BAWAH[0]), 179, _nop)
    cv2.createTrackbar("H_max", "Tuning HSV Kuning", int(KUNING_HSV_ATAS[0]), 179, _nop)
    cv2.createTrackbar("S_min", "Tuning HSV Kuning", int(KUNING_HSV_BAWAH[1]), 255, _nop)
    cv2.createTrackbar("V_min", "Tuning HSV Kuning", int(KUNING_HSV_BAWAH[2]), 255, _nop)

    cap = None
    if sumber_gambar_statis is None:
        cap = cv2.VideoCapture(kamera_index)
        if not cap.isOpened():
            print("Tidak bisa membuka webcam. Coba pakai --gambar path_ke_file.jpg")
            return

    print("Geser trackbar sampai bingkai HIJAU (lubang valid) pas. Tekan 'p' print, 'q' keluar.")
    while True:
        if sumber_gambar_statis is not None:
            frame = sumber_gambar_statis.copy()
        else:
            ok, frame = cap.read()
            if not ok:
                break

        hmin = cv2.getTrackbarPos("H_min", "Tuning HSV Kuning")
        hmax = cv2.getTrackbarPos("H_max", "Tuning HSV Kuning")
        smin = cv2.getTrackbarPos("S_min", "Tuning HSV Kuning")
        vmin = cv2.getTrackbarPos("V_min", "Tuning HSV Kuning")

        KUNING_HSV_BAWAH = np.array([hmin, smin, vmin])
        KUNING_HSV_ATAS = np.array([hmax, 255, 255])

        hasil = deteksi_terowongan_kuning(frame)
        cv2.imshow("Tuning HSV Kuning", hasil.frame_anotasi)
        cv2.imshow("Mask", hasil.info["mask"])

        tombol = cv2.waitKey(30) & 0xFF
        if tombol == ord("q"):
            break
        elif tombol == ord("p"):
            print("KUNING_HSV_BAWAH =", KUNING_HSV_BAWAH.tolist())
            print("KUNING_HSV_ATAS  =", KUNING_HSV_ATAS.tolist())

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


def _main():
    parser = argparse.ArgumentParser(description="Test mandiri deteksi terowongan kuning berlubang")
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
        hasil = deteksi_terowongan_kuning(frame_statis)
        print(hasil.keterangan)
        cv2.imshow("Deteksi Terowongan Kuning", hasil.frame_anotasi)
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
        hasil = deteksi_terowongan_kuning(frame)
        warna = (0, 255, 0) if hasil.terdeteksi else (0, 0, 255)
        cv2.putText(hasil.frame_anotasi, hasil.keterangan, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, warna, 2)
        cv2.imshow("Deteksi Terowongan Kuning (tekan q keluar)", hasil.frame_anotasi)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    _main()
