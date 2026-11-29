#!/usr/bin/env python3
"""
=====================================================================================
MISI KRTI LENGKAP  (revisi: altitude hold closed-loop + dashboard monitoring)
=====================================================================================
Takeoff 1m
  -> cari ArUco (kamera BAWAH, hover diam sampai kebaca)                    [CP1]
  -> maju 9m
       - kamera BAWAH: kalau kotak MERAH kebaca -> diam 10 detik, lanjut lagi
       - kamera DEPAN: terowongan kuning kebaca -> centering lateral (terus jalan)
  -> cari ArUco lagi (hover)                                                [CP2]
  -> belok KIRI 90 derajat (closed-loop)
  -> maju 6m
       - kamera DEPAN: terowongan kuning -> centering lateral (terus jalan)
  -> cari ArUco lagi (hover)                                                [CP3]
  -> naik tambahan 0.5m (target altitude jadi 1.5m, DIPERTAHANKAN closed-loop)
  -> ikuti garis (LINE FOLLOWER) sampai ArUco kebaca lagi                   [CP4]
       - kamera DEPAN: terowongan kuning -> centering lateral (terus jalan)
       - deteksi garis: threshold Otsu adaptif + kontur terbesar + 2 ROI
         (dekat/jauh) + EMA smoothing, exit CP4 pakai konfirmasi 5 frame
  -> reposisi: center di atas ArUco (kamera BAWAH) + heading ABSOLUT ke UTARA
  -> maju 8m
       - kamera DEPAN: terowongan kuning -> centering lateral (terus jalan)
  -> cari kotak BIRU sambil berputar 180 derajat (kamera DEPAN)
       - KETEMU -> approach (kamera DEPAN) -> centering presisi (kamera BAWAH) -> landing
       - TIDAK KETEMU -> naik 5m -> cari kotak BIRU (kamera BAWAH) -> centering -> landing
=====================================================================================
CATATAN REVISI:
- FIX bug altitude "1.5m jadi 1m lagi setelah ArUco kebaca di line follower":
  sebelumnya banyak fase mengirim vz=0 open-loop (percaya ArduPilot menahan
  ketinggian sendiri dari estimasi kecepatan -> gampang drift di SITL/Gazebo).
  Sekarang SEMUA fase gerak (maju, line follower, reposisi, cari/approach
  kotak biru, pencarian) memakai `vz_hold_altitude()` yang closed-loop
  terhadap rel_alt aktual dan sebuah `target_alt` yang eksplisit dilacak di
  main() dan diteruskan ke tiap fungsi.
- Tambahan: dashboard web monitoring (kamera depan/bawah + radar LiDAR +
  daftar tahap misi) ada di modul TERPISAH `web_server.py`, supaya file ini
  tetap fokus ke logika kontrol saja. Lihat `start_web_server()` di main().
=====================================================================================
"""

import time
import math
import threading
import cv2
import numpy as np
from pymavlink import mavutil

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan
from cv_bridge import CvBridge

# --- modul deteksi (sudah ada, jangan diubah di sini) ---
from deteksi_aruco import deteksi_aruco
from deteksi_merah import deteksi_kotak_merah, DELAY_SETELAH_DETEKSI_S as DELAY_MERAH_S
from deteksi_terowongan_kuning import deteksi_terowongan_kuning
from deteksi_biru import deteksi_kotak_biru

# --- dashboard monitoring (sub-file terpisah, lihat web_server.py) ---
from web_server import MonitorState, start_web_server

# ==================== KONFIGURASI UMUM ====================
MAVLINK_CONNECTION = 'udp:127.0.0.1:14550'   # sesuaikan: SITL / /dev/ttyACM0 / dst

TARGET_ALTITUDE = 1.0        # meter, ketinggian takeoff awal
NAIK_TAMBAHAN_SEBELUM_LINE = 0.5   # meter, naik sebelum line follower
NAIK_CARI_BIRU_BAWAH = 5.0         # meter, naik kalau kotak biru tidak ketemu pas muter 180

MAJU_1_JARAK = 9.2           # meter
MAJU_2_JARAK = 5.4        # meter
MAJU_3_JARAK = 8.0           # meter
YAW_BELOK_DERAJAT = 90.0     # belok KIRI setelah maju 9m

KECEPATAN_MAJU = 1.0         # m/s
YAW_RATE_DEG_S = 25.0        # derajat/detik saat berputar

# --- Altitude hold closed-loop ---
ALT_KP = 0.6                 # gain proporsional koreksi altitude
ALT_VZ_MAX = 0.4             # m/s, batas kecepatan vertikal koreksi

# --- Topik kamera & LiDAR ROS 2 (SESUAIKAN dengan nama topik di robot/simulasi kamu) ---
TOPIC_KAMERA_DEPAN = '/camera/front/image'
TOPIC_KAMERA_BAWAH = '/camera/bottom/image'
TOPIC_LIDAR = '/lidar/scan'

# --- Web dashboard ---
WEB_SERVER_PORT = 5000

# --- Centering / visual servoing ---
KP_LATERAL_TEROWONGAN = 0.6
KP_LATERAL_TARGET = 0.5
KECEPATAN_KOREKSI_MAX = 0.5
TOLERANSI_OFFSET_CENTER = 0.08

# --- Toleransi closed-loop umum ---
TOLERANSI_JARAK = 0.3
TOLERANSI_YAW = 3.0
TOLERANSI_ALT = 0.15

LOOP_HZ = 10.0
LOOP_DT = 1.0 / LOOP_HZ

# --- Line follower (CP3 -> CP4) ---
LINE_KP = 0.45
LINE_VX = 0.3                       # m/s, kecepatan maju konstan saat line follower
LINE_AREA_MIN_DEKAT = 300           # piksel (m00), minimum luas ROI dekat supaya valid
LINE_AREA_MIN_JAUH = 300            # piksel (m00), minimum luas ROI jauh supaya valid
LINE_BOBOT_DEKAT = 0.7              # bobot error ROI dekat (kestabilan)
LINE_BOBOT_JAUH = 0.3               # bobot error ROI jauh (antisipasi tikungan)
LINE_SMOOTHING_ALPHA = 0.35         # EMA smoothing vy (0-1), makin kecil makin halus tapi lambat
LINE_TOLERANSI_GARIS_HILANG_DETIK = 0.6   # toleransi gap garis putus-putus sebelum dianggap benar2 hilang
LINE_ARUCO_KONFIRM_FRAME = 5        # jumlah frame ArUco berturut-turut sebelum CP4 dianggap valid


# ==================== TELEMETRY BERSAMA (MAVLink) ====================
class Telemetry:
    def __init__(self):
        self.lock = threading.Lock()
        self.rel_alt = 0.0
        self.local_x = 0.0
        self.local_y = 0.0
        self.local_z = 0.0
        self.yaw_deg = 0.0
        self.armed = False

    def update_from_msg(self, msg):
        mtype = msg.get_type()
        with self.lock:
            if mtype == 'GLOBAL_POSITION_INT':
                self.rel_alt = msg.relative_alt / 1000.0
            elif mtype == 'LOCAL_POSITION_NED':
                self.local_x = msg.x
                self.local_y = msg.y
                self.local_z = msg.z
            elif mtype == 'ATTITUDE':
                self.yaw_deg = math.degrees(msg.yaw) % 360.0
            elif mtype == 'HEARTBEAT':
                self.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)

    def snapshot(self):
        with self.lock:
            return dict(
                rel_alt=self.rel_alt, local_x=self.local_x, local_y=self.local_y,
                yaw_deg=self.yaw_deg, armed=self.armed,
            )


def mavlink_reader_thread(conn, telem, stop_event):
    while not stop_event.is_set():
        msg = conn.recv_match(blocking=True, timeout=1.0)
        if msg is None:
            continue
        telem.update_from_msg(msg)


def telemetry_ke_dashboard_thread(telem, monitor, stop_event):
    """Salin snapshot telemetry ke dashboard tiap 1 detik (buat panel Telemetry)."""
    while not stop_event.is_set():
        st = telem.snapshot()
        monitor.set_telemetry(
            altitude=round(st['rel_alt'], 2),
            heading_deg=round(st['yaw_deg'], 1),
            armed=st['armed'],
        )
        time.sleep(1.0)


# ==================== NODE KAMERA (ROS 2) ====================
class KameraSubscriber(Node):
    """Node generik: subscribe satu topik sensor_msgs/Image, simpan frame terbaru (BGR).
    Kalau `monitor` diisi, frame mentah OTOMATIS dikirim ke dashboard tiap kali datang."""

    def __init__(self, nama_node, topik, label_dashboard=None, monitor=None):
        super().__init__(nama_node)
        self.lock = threading.Lock()
        self.frame = None
        self.bridge = CvBridge()
        self.label_dashboard = label_dashboard
        self.monitor = monitor
        self.create_subscription(Image, topik, self._callback, 10)

    def _callback(self, msg):
        frame_bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        with self.lock:
            self.frame = frame_bgr
        if self.monitor is not None and self.label_dashboard is not None:
            self.monitor.set_frame(self.label_dashboard, frame_bgr)

    def ambil_frame(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()


class LidarMonitorNode(Node):
    """Node ROS 2 murni buat MONITORING LiDAR di dashboard (bukan obstacle avoidance).
    Kalau nanti mau dipakai buat obstacle avoidance juga, tinggal tambah method
    jarak_depan() seperti di versi misi lidar sebelumnya."""

    def __init__(self, topik, monitor):
        super().__init__('lidar_monitor_dashboard')
        self.monitor = monitor
        self.create_subscription(LaserScan, topik, self._callback, 10)

    def _callback(self, msg):
        self.monitor.set_lidar(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_max)


# ==================== FUNGSI DASAR KONTROL MAVLINK ====================
def kirim_kecepatan_body(conn, vx, vy, vz):
    type_mask = (
        mavutil.mavlink.POSITION_TARGET_TYPEMASK_X_IGNORE |
        mavutil.mavlink.POSITION_TARGET_TYPEMASK_Y_IGNORE |
        mavutil.mavlink.POSITION_TARGET_TYPEMASK_Z_IGNORE |
        mavutil.mavlink.POSITION_TARGET_TYPEMASK_AX_IGNORE |
        mavutil.mavlink.POSITION_TARGET_TYPEMASK_AY_IGNORE |
        mavutil.mavlink.POSITION_TARGET_TYPEMASK_AZ_IGNORE |
        mavutil.mavlink.POSITION_TARGET_TYPEMASK_YAW_IGNORE |
        mavutil.mavlink.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE
    )
    conn.mav.set_position_target_local_ned_send(
        0, conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED, type_mask,
        0, 0, 0, vx, vy, vz, 0, 0, 0, 0, 0
    )


def vz_hold_altitude(telem, target_alt):
    """Hitung vz (m/s, NED) buat MENAHAN target_alt closed-loop. Dipakai di semua
    fase gerak supaya altitude tidak drift (FIX bug 1.5m -> 1m)."""
    error = target_alt - telem.snapshot()['rel_alt']
    vz = -ALT_KP * error   # NED: z positif = turun, jadi butuh climb -> vz negatif
    return float(max(-ALT_VZ_MAX, min(ALT_VZ_MAX, vz)))


def kirim_gerak_hold_alt(conn, telem, vx, vy, target_alt):
    """Kirim vx,vy sesuai perintah, vz dihitung otomatis buat menahan target_alt."""
    kirim_kecepatan_body(conn, vx, vy, vz_hold_altitude(telem, target_alt))


def set_mode_guided(conn):
    mode_id = conn.mode_mapping()['GUIDED']
    conn.mav.set_mode_send(conn.target_system, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, mode_id)
    time.sleep(1)


def arm_dan_tunggu(conn):
    print("[MISI] Arming...")
    conn.arducopter_arm()
    conn.motors_armed_wait()
    print("[MISI] Drone armed.")


def takeoff_closed_loop(conn, telem, target_alt):
    print(f"[MISI] Takeoff menuju {target_alt} m...")
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, target_alt
    )
    t0 = time.time()
    while True:
        if telem.snapshot()['rel_alt'] >= target_alt - TOLERANSI_ALT:
            break
        if time.time() - t0 > 20.0:
            print("[MISI] PERINGATAN: timeout takeoff, lanjut tetap.")
            break
        time.sleep(LOOP_DT)
    print(f"[MISI] Takeoff selesai, alt={telem.snapshot()['rel_alt']:.2f} m")


def naik_closed_loop(conn, telem, delta_alt, alt_sekarang):
    """Naik tambahan delta_alt meter dari alt_sekarang (target eksplisit, BUKAN rel_alt
    instan, supaya konsisten dgn target_alt yang dilacak di main()). Return target_alt baru."""
    target_alt = alt_sekarang + delta_alt
    print(f"[MISI] Naik tambahan {delta_alt} m -> target alt {target_alt:.2f} m...")
    t0 = time.time()
    while True:
        alt_now = telem.snapshot()['rel_alt']
        if alt_now >= target_alt - TOLERANSI_ALT:
            kirim_kecepatan_body(conn, 0, 0, 0)
            break
        kirim_gerak_hold_alt(conn, telem, 0, 0, target_alt)
        if time.time() - t0 > 15.0:
            print("[MISI] PERINGATAN: timeout naik, lanjut tetap.")
            break
        time.sleep(LOOP_DT)
    print(f"[MISI] Naik selesai, alt={telem.snapshot()['rel_alt']:.2f} m (target {target_alt:.2f} m)")
    return target_alt

def ubah_altitude_closed_loop(conn, telem, target_alt_baru):
    """Mengeksekusi manuver naik atau turun dengan komparasi error absolut."""
    print(f"[MISI] Mengubah ketinggian ke target {target_alt_baru:.2f} m...")
    t0 = time.time()
    while True:
        alt_now = telem.snapshot()['rel_alt']
        
        # Evaluasi nilai absolut mengamankan logika pergerakan untuk turun
        if abs(alt_now - target_alt_baru) <= TOLERANSI_ALT:
            kirim_kecepatan_body(conn, 0, 0, 0)
            break
        
        # vz_hold_altitude secara otomatis mengalkulasi vektor z (naik/turun)
        kirim_gerak_hold_alt(conn, telem, 0, 0, target_alt_baru)
        
        if time.time() - t0 > 15.0:
            print("[MISI] PERINGATAN: timeout ubah ketinggian, lanjut tetap.")
            break
        time.sleep(LOOP_DT)
    
    print(f"[MISI] Ketinggian tercapai, alt={telem.snapshot()['rel_alt']:.2f} m")
    return target_alt_baru


def selisih_sudut(a, b):
    return (a - b + 180) % 360 - 180


def belok_closed_loop(conn, telem, derajat, arah='kiri'):
    direction = -1 if arah == 'kiri' else 1
    yaw_awal = telem.snapshot()['yaw_deg']
    yaw_target = (yaw_awal + direction * derajat) % 360.0
    print(f"[MISI] Belok {arah} {derajat} derajat ({yaw_awal:.1f} -> {yaw_target:.1f})...")

    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_CONDITION_YAW, 0,
        derajat, YAW_RATE_DEG_S, direction, 1, 0, 0, 0
    )
    t0 = time.time()
    while True:
        selisih = abs(selisih_sudut(telem.snapshot()['yaw_deg'], yaw_target))
        if selisih <= TOLERANSI_YAW:
            break
        if time.time() - t0 > 15.0:
            print("[MISI] PERINGATAN: timeout belok, lanjut tetap.")
            break
        time.sleep(LOOP_DT)
    print(f"[MISI] Belok selesai, heading={telem.snapshot()['yaw_deg']:.1f} derajat")


def yaw_absolut_closed_loop(conn, telem, target_deg):
    yaw_now = telem.snapshot()['yaw_deg']
    print(f"[MISI] Reposisi heading absolut ke {target_deg} derajat (sekarang {yaw_now:.1f})...")
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_CONDITION_YAW, 0,
        target_deg, YAW_RATE_DEG_S, 0, 0, 0, 0, 0
    )
    t0 = time.time()
    while True:
        selisih = abs(selisih_sudut(telem.snapshot()['yaw_deg'], target_deg))
        if selisih <= TOLERANSI_YAW:
            break
        if time.time() - t0 > 15.0:
            print("[MISI] PERINGATAN: timeout reposisi heading, lanjut tetap.")
            break
        time.sleep(LOOP_DT)
    print(f"[MISI] Heading absolut tercapai: {telem.snapshot()['yaw_deg']:.1f} derajat")


def landing_closed_loop(conn, telem):
    print("[MISI] Landing...")
    mode_id = conn.mode_mapping()['LAND']
    conn.mav.set_mode_send(conn.target_system, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, mode_id)
    t0 = time.time()
    while True:
        if not telem.snapshot()['armed']:
            print("[MISI] Drone sudah landing & disarm.")
            break
        if time.time() - t0 > 30.0:
            print("[MISI] PERINGATAN: timeout menunggu landing/disarm.")
            break
        time.sleep(LOOP_DT)


# ==================== FUNGSI BANTU DETEKSI / VISUAL SERVOING ====================
def cek_terowongan_dan_koreksi(kamera_depan):
    frame = kamera_depan.ambil_frame()
    if frame is None:
        return 0.0
    hasil = deteksi_terowongan_kuning(frame)
    if not hasil.terdeteksi:
        return 0.0
    offset_x = hasil.info["offset_x_normalized"]
    return float(max(-KECEPATAN_KOREKSI_MAX, min(KECEPATAN_KOREKSI_MAX, offset_x * KP_LATERAL_TEROWONGAN)))


def hover_cari_aruco(conn, telem, kamera_bawah, label_cp, target_alt):
    print(f"[MISI] {label_cp}: hover, mencari ArUco (kamera bawah)...")
    while True:
        kirim_gerak_hold_alt(conn, telem, 0, 0, target_alt)
        frame = kamera_bawah.ambil_frame()
        if frame is not None:
            hasil = deteksi_aruco(frame)
            if hasil.terdeteksi:
                print(f"[MISI] {label_cp}: {hasil.keterangan}")
                break
        time.sleep(LOOP_DT)


def maju_closed_loop_dengan_koreksi(conn, telem, kamera_depan, kamera_bawah, jarak_target,
                                     target_alt, cek_merah=False):
    print(f"[MISI] Maju {jarak_target} m (cek_merah={cek_merah}, target_alt={target_alt:.2f})...")
    start = telem.snapshot()
    x0, y0 = start['local_x'], start['local_y']
    sudah_hold_merah = False

    while True:
        if cek_merah and not sudah_hold_merah:
            frame_bawah = kamera_bawah.ambil_frame()
            if frame_bawah is not None:
                hasil_merah = deteksi_kotak_merah(frame_bawah)
                if hasil_merah.terdeteksi:
                    print(f"[MISI] {hasil_merah.keterangan} -> diam {DELAY_MERAH_S:.0f} detik...")
                    t_hold = time.time()
                    while time.time() - t_hold < DELAY_MERAH_S:
                        kirim_gerak_hold_alt(conn, telem, 0, 0, target_alt)
                        time.sleep(LOOP_DT)
                    sudah_hold_merah = True
                    print("[MISI] Lanjut maju setelah hold merah.")
                    continue

        vy_koreksi = cek_terowongan_dan_koreksi(kamera_depan)
        kirim_gerak_hold_alt(conn, telem, KECEPATAN_MAJU, vy_koreksi, target_alt)

        pos = telem.snapshot()
        jarak_tempuh = math.hypot(pos['local_x'] - x0, pos['local_y'] - y0)
        if jarak_tempuh >= jarak_target - TOLERANSI_JARAK:
            print(f"[MISI] Jarak tempuh {jarak_tempuh:.2f} m, target tercapai.")
            break
        time.sleep(LOOP_DT)

    kirim_kecepatan_body(conn, 0, 0, 0)
    time.sleep(0.5)


def line_follower_hingga_aruco(conn, telem, kamera_depan, kamera_bawah, target_alt, waktu_buta_detik=4.0):
    print(f"[MISI] Mulai line follower (target_alt={target_alt:.2f}), mencari ArUco sbg exit condition...")
    print(f"[MISI] Mengabaikan ArUco selama {waktu_buta_detik} detik untuk keluar dari CP3.")

    def hitung_koreksi_line_follower(frame_bawah):
        """
        Deteksi garis pakai threshold OTSU (adaptif per-frame -> tahan perubahan
        pencahayaan antar run SITL, beda dgn threshold V<50 yg di-hardcode sebelumnya)
        + KONTUR TERBESAR (bukan momen seluruh mask, supaya noise/objek hitam lain
        di frame tidak ikut menggeser titik pusat).
        Dua ROI (dekat & jauh) digabung berbobot supaya drone mulai koreksi LEBIH
        AWAL saat mendekati tikungan, bukan cuma bereaksi saat sudah di atas garis.
        Return None kalau garis benar-benar tidak kelihatan sama sekali.
        """
        gray = cv2.cvtColor(frame_bawah, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))  # sambung garis putus-putus
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))     # buang noise kecil

        tinggi, lebar = mask.shape[:2]

        kontur, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not any(cv2.contourArea(c) > 300 for c in kontur):
            return None

        def cx_dari_roi(y0, y1, area_min):
            M = cv2.moments(mask[y0:y1, :])
            if M["m00"] < area_min:
                return None
            return M["m10"] / M["m00"]

        cx_dekat = cx_dari_roi(int(tinggi * 0.66), tinggi, LINE_AREA_MIN_DEKAT)
        cx_jauh = cx_dari_roi(int(tinggi * 0.33), int(tinggi * 0.66), LINE_AREA_MIN_JAUH)

        if cx_dekat is None:
            return None  # ROI dekat (paling menentukan posisi drone SAAT INI) kosong

        error_dekat = (cx_dekat - lebar / 2.0) / (lebar / 2.0)
        if cx_jauh is not None:
            error_jauh = (cx_jauh - lebar / 2.0) / (lebar / 2.0)
            error_gabungan = LINE_BOBOT_DEKAT * error_dekat + LINE_BOBOT_JAUH * error_jauh
        else:
            error_gabungan = error_dekat

        return LINE_VX, float(error_gabungan * LINE_KP)

    waktu_mulai = time.time()
    waktu_terakhir_lihat_garis = time.time()
    vy_smooth = 0.0
    hitung_konfirmasi_aruco = 0

    while True:
        frame_bawah = kamera_bawah.ambil_frame()

        if frame_bawah is not None:
            # Waktu buta ArUco (bypass CP3), DIPERKUAT dengan konfirmasi N frame
            # berturut-turut supaya 1 frame ArUco blur/false-positive tidak
            # langsung memotong line follower sebelum benar-benar sampai CP4.
            if (time.time() - waktu_mulai) > waktu_buta_detik:
                hasil_aruco = deteksi_aruco(frame_bawah)
                if hasil_aruco.terdeteksi:
                    hitung_konfirmasi_aruco += 1
                    if hitung_konfirmasi_aruco >= LINE_ARUCO_KONFIRM_FRAME:
                        print(f"[MISI] Line follower selesai, menemukan CP4: {hasil_aruco.keterangan}")
                        break
                else:
                    hitung_konfirmasi_aruco = 0

            hasil_line = hitung_koreksi_line_follower(frame_bawah)
            if hasil_line is not None:
                vx, vy_line = hasil_line
                waktu_terakhir_lihat_garis = time.time()
            else:
                vx = LINE_VX
                # Garis hilang sesaat (gap putus-putus / pas di tengah tikungan) ->
                # PERTAHANKAN koreksi terakhir yg diketahui selama toleransi singkat,
                # jangan langsung vy=0 (lurus buta) yg bikin drone keluar jalur.
                if (time.time() - waktu_terakhir_lihat_garis) < LINE_TOLERANSI_GARIS_HILANG_DETIK:
                    vy_line = vy_smooth
                else:
                    vy_line = 0.0
        else:
            vx, vy_line = 0.0, vy_smooth

        # EMA smoothing supaya drone tidak zig-zag/osilasi tiap frame
        vy_smooth = LINE_SMOOTHING_ALPHA * vy_line + (1 - LINE_SMOOTHING_ALPHA) * vy_smooth

        # Pertahankan juga logika penghindaran rintangan/terowongan kuning di depan jika ada
        vy_terowongan = cek_terowongan_dan_koreksi(kamera_depan)
        vy_total = float(max(-KECEPATAN_KOREKSI_MAX, min(KECEPATAN_KOREKSI_MAX, vy_smooth + vy_terowongan)))

        kirim_gerak_hold_alt(conn, telem, vx, vy_total, target_alt)
        time.sleep(LOOP_DT)

    kirim_kecepatan_body(conn, 0, 0, 0)
    time.sleep(0.5)


def reposisi_tengah_aruco_dan_utara(conn, telem, kamera_bawah, target_alt):
    print(f"[MISI] Reposisi: centering di atas ArUco (target_alt={target_alt:.2f})...")
    t0 = time.time()
    while True:
        frame = kamera_bawah.ambil_frame()
        if frame is None:
            kirim_gerak_hold_alt(conn, telem, 0, 0, target_alt)
            time.sleep(LOOP_DT)
            continue
        hasil = deteksi_aruco(frame)
        if not hasil.terdeteksi or not hasil.info["ids"]:
            kirim_gerak_hold_alt(conn, telem, 0, 0, target_alt)
            time.sleep(LOOP_DT)
            continue

        marker_id = hasil.info["ids"][0]
        cx, cy = hasil.info["pusat"][marker_id]
        tinggi, lebar = frame.shape[:2]
        offset_x = (cx - lebar / 2.0) / (lebar / 2.0)
        offset_y = (cy - tinggi / 2.0) / (tinggi / 2.0)

        if abs(offset_x) <= TOLERANSI_OFFSET_CENTER and abs(offset_y) <= TOLERANSI_OFFSET_CENTER:
            kirim_kecepatan_body(conn, 0, 0, 0)
            print("[MISI] Sudah center di atas ArUco.")
            break

        vy = float(max(-KECEPATAN_KOREKSI_MAX, min(KECEPATAN_KOREKSI_MAX, offset_x * KP_LATERAL_TARGET)))
        vx = float(max(-KECEPATAN_KOREKSI_MAX, min(KECEPATAN_KOREKSI_MAX, -offset_y * KP_LATERAL_TARGET)))
        kirim_gerak_hold_alt(conn, telem, vx, vy, target_alt)

        if time.time() - t0 > 20.0:
            print("[MISI] PERINGATAN: timeout centering ArUco, lanjut tetap.")
            break
        time.sleep(LOOP_DT)

    yaw_absolut_closed_loop(conn, telem, target_deg=0.0)  # 0 derajat = Utara


def cari_biru_sambil_berputar(conn, telem, kamera_depan, derajat_total=180.0):
    print(f"[MISI] Mencari kotak biru sambil berputar {derajat_total} derajat...")
    yaw_awal = telem.snapshot()['yaw_deg']
    direction = 1

    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_CONDITION_YAW, 0,
        derajat_total, YAW_RATE_DEG_S, direction, 1, 0, 0, 0
    )
    yaw_target = (yaw_awal + direction * derajat_total) % 360.0

    while True:
        frame = kamera_depan.ambil_frame()
        if frame is not None:
            hasil = deteksi_kotak_biru(frame)
            if hasil.terdeteksi:
                print(f"[MISI] {hasil.keterangan} -> hentikan putaran.")
                kirim_kecepatan_body(conn, 0, 0, 0)
                conn.mav.command_long_send(
                    conn.target_system, conn.target_component,
                    mavutil.mavlink.MAV_CMD_CONDITION_YAW, 0,
                    0, YAW_RATE_DEG_S, 0, 1, 0, 0, 0
                )
                return True

        selisih = abs(selisih_sudut(telem.snapshot()['yaw_deg'], yaw_target))
        if selisih <= TOLERANSI_YAW:
            print("[MISI] Selesai berputar 180 derajat, kotak biru tidak ketemu.")
            return False
        time.sleep(LOOP_DT)


def approach_dan_landing_biru(conn, telem, kamera_depan, kamera_bawah, target_alt, luas_dekat_px=15000):
    print(f"[MISI] Approach menuju kotak biru (kamera depan, target_alt={target_alt:.2f})...")
    t0 = time.time()
    while True:
        frame = kamera_depan.ambil_frame()
        if frame is None:
            kirim_gerak_hold_alt(conn, telem, 0, 0, target_alt)
            time.sleep(LOOP_DT)
            continue
        hasil = deteksi_kotak_biru(frame)
        if not hasil.terdeteksi:
            kirim_gerak_hold_alt(conn, telem, 0.3, 0, target_alt)
        else:
            if hasil.info["luas_px"] >= luas_dekat_px:
                kirim_kecepatan_body(conn, 0, 0, 0)
                print("[MISI] Sudah cukup dekat, pindah ke centering kamera bawah.")
                break
            vy = float(max(-KECEPATAN_KOREKSI_MAX, min(KECEPATAN_KOREKSI_MAX,
                        hasil.info["offset_x_normalized"] * KP_LATERAL_TARGET)))
            kirim_gerak_hold_alt(conn, telem, 0.4, vy, target_alt)

        if time.time() - t0 > 30.0:
            print("[MISI] PERINGATAN: timeout approach kotak biru, coba centering bawah langsung.")
            break
        time.sleep(LOOP_DT)

    centering_dan_landing_dari_bawah(conn, telem, kamera_bawah, target_alt)


def centering_dan_landing_dari_bawah(conn, telem, kamera_bawah, target_alt):
    print(f"[MISI] Centering presisi (kamera bawah, target_alt={target_alt:.2f}) sebelum landing...")
    t0 = time.time()
    while True:
        frame = kamera_bawah.ambil_frame()
        if frame is None:
            kirim_gerak_hold_alt(conn, telem, 0, 0, target_alt)
            time.sleep(LOOP_DT)
            continue
        hasil = deteksi_kotak_biru(frame)
        if not hasil.terdeteksi:
            kirim_gerak_hold_alt(conn, telem, 0, 0, target_alt)
            if time.time() - t0 > 20.0:
                print("[MISI] PERINGATAN: kotak biru hilang dari kamera bawah, landing di posisi sekarang.")
                break
            time.sleep(LOOP_DT)
            continue

        offset_x = hasil.info["offset_x_normalized"]
        offset_y = hasil.info["offset_y_normalized"]

        if abs(offset_x) <= TOLERANSI_OFFSET_CENTER and abs(offset_y) <= TOLERANSI_OFFSET_CENTER:
            print("[MISI] Sudah center di atas kotak biru, landing.")
            break

        vy = float(max(-KECEPATAN_KOREKSI_MAX, min(KECEPATAN_KOREKSI_MAX, offset_x * KP_LATERAL_TARGET)))
        vx = float(max(-KECEPATAN_KOREKSI_MAX, min(KECEPATAN_KOREKSI_MAX, -offset_y * KP_LATERAL_TARGET)))
        kirim_gerak_hold_alt(conn, telem, vx, vy, target_alt)

        if time.time() - t0 > 25.0:
            print("[MISI] PERINGATAN: timeout centering kotak biru, landing di posisi sekarang.")
            break
        time.sleep(LOOP_DT)

    landing_closed_loop(conn, telem)


def cari_biru_dari_bawah_lalu_landing(conn, telem, kamera_bawah, target_alt):
    print(f"[MISI] Mencari kotak biru pakai kamera bawah (target_alt={target_alt:.2f})...")
    if _hover_cek_biru_bawah(conn, telem, kamera_bawah, target_alt, timeout=5.0):
        centering_dan_landing_dari_bawah(conn, telem, kamera_bawah, target_alt)
        return

    print("[MISI] Belum kelihatan, mulai pola pencarian kotak melebar...")
    arah_gerak = [(1, 0), (0, 1), (-1, 0), (0, -1)]  # depan, kanan, belakang, kiri (body frame)
    panjang_langkah = 1.0
    for putaran in range(1, 4):
        for dx, dy in arah_gerak:
            for _ in range(putaran):
                _gerak_lurus_singkat(conn, telem, dx * KECEPATAN_MAJU, dy * KECEPATAN_MAJU,
                                     panjang_langkah, target_alt)
                if _hover_cek_biru_bawah(conn, telem, kamera_bawah, target_alt, timeout=2.0):
                    centering_dan_landing_dari_bawah(conn, telem, kamera_bawah, target_alt)
                    return

    print("[MISI] PERINGATAN: kotak biru tidak ditemukan setelah pencarian, landing darurat di posisi sekarang.")
    landing_closed_loop(conn, telem)


def _hover_cek_biru_bawah(conn, telem, kamera_bawah, target_alt, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        kirim_gerak_hold_alt(conn, telem, 0, 0, target_alt)
        frame = kamera_bawah.ambil_frame()
        if frame is not None and deteksi_kotak_biru(frame).terdeteksi:
            return True
        time.sleep(LOOP_DT)
    return False


def _gerak_lurus_singkat(conn, telem, vx, vy, jarak_m, target_alt):
    t_perkiraan = jarak_m / max(abs(vx) + abs(vy), 0.1)
    t0 = time.time()
    while time.time() - t0 < t_perkiraan:
        kirim_gerak_hold_alt(conn, telem, vx, vy, target_alt)
        time.sleep(LOOP_DT)
    kirim_kecepatan_body(conn, 0, 0, 0)
    time.sleep(0.3)


# ==================== DAFTAR TAHAP MISI (buat dashboard) ====================
MISI_STEPS = [
    "Takeoff 1m",
    "CP1: Cari ArUco",
    "Maju 9m",
    "CP2: Cari ArUco",
    "Belok kiri 90 derajat",
    "Maju 6m",
    "CP3: Cari ArUco",
    "Naik 0.5m",
    "Line follower -> CP4",
    "Turun ke 1m",
    "Reposisi tengah ArUco + heading Utara",
    "Maju 8m",
    "Cari kotak biru (berputar 180)",
    "Approach & landing kotak biru",
    "Selesai",
]


# ==================== MAIN ====================
def main():
    rclpy.init()

    monitor = MonitorState(MISI_STEPS)
    start_web_server(monitor, port=WEB_SERVER_PORT)

    kamera_depan = KameraSubscriber('kamera_depan_sub', TOPIC_KAMERA_DEPAN, 'depan', monitor)
    kamera_bawah = KameraSubscriber('kamera_bawah_sub', TOPIC_KAMERA_BAWAH, 'bawah', monitor)
    lidar_node = LidarMonitorNode(TOPIC_LIDAR, monitor)

    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(kamera_depan)
    executor.add_node(kamera_bawah)
    executor.add_node(lidar_node)
    ros_thread = threading.Thread(target=executor.spin, daemon=True)
    ros_thread.start()

    print(f"[MISI] Menghubungkan ke {MAVLINK_CONNECTION}...")
    conn = mavutil.mavlink_connection(MAVLINK_CONNECTION)
    conn.wait_heartbeat()
    print(f"[MISI] Heartbeat diterima dari sistem {conn.target_system}, komponen {conn.target_component}")

    telem = Telemetry()
    stop_event = threading.Event()
    reader = threading.Thread(target=mavlink_reader_thread, args=(conn, telem, stop_event), daemon=True)
    reader.start()
    telem_dash = threading.Thread(target=telemetry_ke_dashboard_thread, args=(telem, monitor, stop_event), daemon=True)
    telem_dash.start()

    conn.mav.request_data_stream_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1
    )

    try:
        set_mode_guided(conn)
        arm_dan_tunggu(conn)

        monitor.set_tahap("Takeoff 1m")
        takeoff_closed_loop(conn, telem, TARGET_ALTITUDE)
        alt_target = TARGET_ALTITUDE   # <- dilacak eksplisit, dipakai semua fase berikutnya

        monitor.set_tahap("CP1: Cari ArUco")
        hover_cari_aruco(conn, telem, kamera_bawah, "CP1", alt_target)

        monitor.set_tahap("Maju 9m")
        maju_closed_loop_dengan_koreksi(conn, telem, kamera_depan, kamera_bawah, MAJU_1_JARAK,
                                         alt_target, cek_merah=True)

        monitor.set_tahap("CP2: Cari ArUco")
        hover_cari_aruco(conn, telem, kamera_bawah, "CP2", alt_target)

        monitor.set_tahap("Belok kiri 90 derajat")
        belok_closed_loop(conn, telem, YAW_BELOK_DERAJAT, arah='kiri')

        monitor.set_tahap("Maju 6m")
        maju_closed_loop_dengan_koreksi(conn, telem, kamera_depan, kamera_bawah, MAJU_2_JARAK,
                                         alt_target, cek_merah=False)

        monitor.set_tahap("CP3: Cari ArUco")
        hover_cari_aruco(conn, telem, kamera_bawah, "CP3", alt_target)

        monitor.set_tahap("Naik 0.5m")
        alt_target = naik_closed_loop(conn, telem, NAIK_TAMBAHAN_SEBELUM_LINE, alt_target)

        monitor.set_tahap("Line follower -> CP4")
        line_follower_hingga_aruco(conn, telem, kamera_depan, kamera_bawah, alt_target)

        # --- FASE PENURUNAN KETINGGIAN SETELAH CP4 DITEMUKAN ---
        monitor.set_tahap("Turun ke 1m")
        alt_target = ubah_altitude_closed_loop(conn, telem, TARGET_ALTITUDE)

        monitor.set_tahap("Reposisi tengah ArUco + heading Utara")
        reposisi_tengah_aruco_dan_utara(conn, telem, kamera_bawah, alt_target)

        monitor.set_tahap("Maju 8m")
        maju_closed_loop_dengan_koreksi(conn, telem, kamera_depan, kamera_bawah, MAJU_3_JARAK,
                                         alt_target, cek_merah=False)

        monitor.set_tahap("Cari kotak biru (berputar 180)")
        ketemu = cari_biru_sambil_berputar(conn, telem, kamera_depan, derajat_total=180.0)

        monitor.set_tahap("Approach & landing kotak biru")
        if ketemu:
            approach_dan_landing_biru(conn, telem, kamera_depan, kamera_bawah, alt_target)
        else:
            alt_target = naik_closed_loop(conn, telem, NAIK_CARI_BIRU_BAWAH, alt_target)
            cari_biru_dari_bawah_lalu_landing(conn, telem, kamera_bawah, alt_target)

        monitor.set_tahap("Selesai")
        print("[MISI] Misi selesai.")

    except KeyboardInterrupt:
        print("[MISI] Dihentikan manual, landing darurat...")
        landing_closed_loop(conn, telem)

    finally:
        stop_event.set()
        reader.join(timeout=2.0)
        executor.shutdown()
        kamera_depan.destroy_node()
        kamera_bawah.destroy_node()
        lidar_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
