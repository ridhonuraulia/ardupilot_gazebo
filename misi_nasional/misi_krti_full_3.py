#!/usr/bin/env python3
"""
=====================================================================================
MISI KRTI LENGKAP  (revisi: Maju 30m -> Belok Kiri -> Naik 7m -> Maju 4m Cari Biru)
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

# --- modul deteksi ---
from deteksi_aruco import deteksi_aruco
from deteksi_merah import deteksi_kotak_merah, DELAY_SETELAH_DETEKSI_S as DELAY_MERAH_S
from deteksi_terowongan_kuning import deteksi_terowongan_kuning
from deteksi_biru import deteksi_kotak_biru

# --- dashboard monitoring ---
from web_server import MonitorState, start_web_server

# ==================== KONFIGURASI UMUM ====================
MAVLINK_CONNECTION = 'udp:127.0.0.1:14550'   

TARGET_ALTITUDE = 1.0        
NAIK_TAMBAHAN_SEBELUM_LINE = 1.0   

MAJU_1_JARAK = 9.2           
MAJU_2_JARAK = 5.4        
YAW_BELOK_DERAJAT = 90.0     

KECEPATAN_MAJU = 1.0         
YAW_RATE_DEG_S = 25.0        

# --- Altitude hold closed-loop ---
ALT_KP = 0.6                 
ALT_VZ_MAX = 0.4             

# --- Topik kamera & LiDAR ROS 2 ---
TOPIC_KAMERA_DEPAN = '/camera/front/image'
TOPIC_KAMERA_BAWAH = '/camera/bottom/image'
TOPIC_LIDAR = '/lidar/scan'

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
        if msg is None: continue
        telem.update_from_msg(msg)

def telemetry_ke_dashboard_thread(telem, monitor, stop_event):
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
        with self.lock: self.frame = frame_bgr
        if self.monitor is not None and self.label_dashboard is not None:
            self.monitor.set_frame(self.label_dashboard, frame_bgr)

    def ambil_frame(self):
        with self.lock: return None if self.frame is None else self.frame.copy()

class LidarMonitorNode(Node):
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
    error = target_alt - telem.snapshot()['rel_alt']
    vz = -ALT_KP * error
    return float(max(-ALT_VZ_MAX, min(ALT_VZ_MAX, vz)))

def kirim_gerak_hold_alt(conn, telem, vx, vy, target_alt):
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
        if telem.snapshot()['rel_alt'] >= target_alt - TOLERANSI_ALT: break
        if time.time() - t0 > 20.0: break
        time.sleep(LOOP_DT)
    print(f"[MISI] Takeoff selesai, alt={telem.snapshot()['rel_alt']:.2f} m")

def naik_closed_loop(conn, telem, delta_alt, alt_sekarang):
    target_alt = alt_sekarang + delta_alt
    print(f"[MISI] Naik tambahan {delta_alt} m -> target alt {target_alt:.2f} m...")
    t0 = time.time()
    while True:
        alt_now = telem.snapshot()['rel_alt']
        if alt_now >= target_alt - TOLERANSI_ALT:
            kirim_kecepatan_body(conn, 0, 0, 0)
            break
        kirim_gerak_hold_alt(conn, telem, 0, 0, target_alt)
        if time.time() - t0 > 15.0: break
        time.sleep(LOOP_DT)
    return target_alt

def ubah_altitude_closed_loop(conn, telem, target_alt_baru):
    print(f"[MISI] Mengubah ketinggian ke target {target_alt_baru:.2f} m...")
    t0 = time.time()
    while True:
        alt_now = telem.snapshot()['rel_alt']
        if abs(alt_now - target_alt_baru) <= TOLERANSI_ALT:
            kirim_kecepatan_body(conn, 0, 0, 0)
            break
        kirim_gerak_hold_alt(conn, telem, 0, 0, target_alt_baru)
        if time.time() - t0 > 15.0: break
        time.sleep(LOOP_DT)
    print(f"[MISI] Ketinggian tercapai, alt={telem.snapshot()['rel_alt']:.2f} m")
    return target_alt_baru

def belok_closed_loop(conn, telem, derajat, arah='kiri'):
    direction = -1 if arah == 'kiri' else 1
    yaw_awal = telem.snapshot()['yaw_deg']
    yaw_target = (yaw_awal + direction * derajat) % 360.0
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_CONDITION_YAW, 0,
        derajat, YAW_RATE_DEG_S, direction, 1, 0, 0, 0
    )
    t0 = time.time()
    while True:
        if abs((telem.snapshot()['yaw_deg'] - yaw_target + 180) % 360 - 180) <= TOLERANSI_YAW: break
        if time.time() - t0 > 15.0: break
        time.sleep(LOOP_DT)

def yaw_absolut_closed_loop(conn, telem, target_deg):
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_CONDITION_YAW, 0,
        target_deg, YAW_RATE_DEG_S, 0, 0, 0, 0, 0
    )
    t0 = time.time()
    while True:
        if abs((telem.snapshot()['yaw_deg'] - target_deg + 180) % 360 - 180) <= TOLERANSI_YAW: break
        if time.time() - t0 > 15.0: break
        time.sleep(LOOP_DT)

def landing_closed_loop(conn, telem):
    print("[MISI] Landing...")
    mode_id = conn.mode_mapping()['LAND']
    conn.mav.set_mode_send(conn.target_system, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, mode_id)
    t0 = time.time()
    while True:
        if not telem.snapshot()['armed']: break
        if time.time() - t0 > 30.0: break
        time.sleep(LOOP_DT)


# ==================== FUNGSI BANTU DETEKSI / VISUAL SERVOING ====================
def cek_terowongan_dan_koreksi(kamera_depan):
    frame = kamera_depan.ambil_frame()
    if frame is None: return 0.0
    hasil = deteksi_terowongan_kuning(frame)
    if not hasil.terdeteksi: return 0.0
    offset_x = hasil.info["offset_x_normalized"]
    return float(max(-KECEPATAN_KOREKSI_MAX, min(KECEPATAN_KOREKSI_MAX, offset_x * KP_LATERAL_TEROWONGAN)))

def hover_cari_aruco(conn, telem, kamera_bawah, label_cp, target_alt):
    print(f"[MISI] {label_cp}: hover, mencari ArUco (kamera bawah)...")
    while True:
        kirim_gerak_hold_alt(conn, telem, 0, 0, target_alt)
        frame = kamera_bawah.ambil_frame()
        if frame is not None:
            hasil = deteksi_aruco(frame)
            if hasil.terdeteksi: break
        time.sleep(LOOP_DT)

def maju_closed_loop_dengan_koreksi(conn, telem, kamera_depan, kamera_bawah, jarak_target, target_alt, cek_merah=False):
    start = telem.snapshot()
    x0, y0 = start['local_x'], start['local_y']
    sudah_hold_merah = False

    while True:
        if cek_merah and not sudah_hold_merah:
            frame_bawah = kamera_bawah.ambil_frame()
            if frame_bawah is not None and deteksi_kotak_merah(frame_bawah).terdeteksi:
                t_hold = time.time()
                while time.time() - t_hold < DELAY_MERAH_S:
                    kirim_gerak_hold_alt(conn, telem, 0, 0, target_alt)
                    time.sleep(LOOP_DT)
                sudah_hold_merah = True
                continue

        vy_koreksi = cek_terowongan_dan_koreksi(kamera_depan)
        kirim_gerak_hold_alt(conn, telem, KECEPATAN_MAJU, vy_koreksi, target_alt)

        pos = telem.snapshot()
        if math.hypot(pos['local_x'] - x0, pos['local_y'] - y0) >= jarak_target - TOLERANSI_JARAK: break
        time.sleep(LOOP_DT)
    kirim_kecepatan_body(conn, 0, 0, 0)
    time.sleep(0.5)

def line_follower_hingga_aruco(conn, telem, kamera_depan, kamera_bawah, target_alt, waktu_buta_detik=4.0):
    print(f"[MISI] Mulai line follower cerdas (Dual ROI). Target alt={target_alt:.2f}m...")
    
    def hitung_vektor_garis(frame_bawah):
        tinggi, lebar = frame_bawah.shape[:2]
        hsv = cv2.cvtColor(frame_bawah, cv2.COLOR_BGR2HSV)
        
        # Ekstraksi warna hitam
        mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 50]))
        mask_dilated = cv2.dilate(mask, np.ones((15, 15), np.uint8), iterations=1)
        
        # 1. ROI Bawah (Masa Kini): Posisi garis tepat di bawah drone
        batas_bawah_y1 = int(tinggi * 0.6)
        batas_bawah_y2 = int(tinggi * 0.9)
        roi_bawah = mask_dilated[batas_bawah_y1:batas_bawah_y2, 0:lebar]
        
        # 2. ROI Atas (Masa Depan): Posisi garis di kejauhan depan
        batas_atas_y1 = int(tinggi * 0.2)
        batas_atas_y2 = int(tinggi * 0.5)
        roi_atas = mask_dilated[batas_atas_y1:batas_atas_y2, 0:lebar]
        
        M_bawah = cv2.moments(roi_bawah)
        M_atas = cv2.moments(roi_atas)
        
        cx_bawah = lebar / 2.0
        cx_atas = lebar / 2.0
        bawah_valid = False
        atas_valid = False
        
        if M_bawah["m00"] > 500:
            cx_bawah = int(M_bawah["m10"] / M_bawah["m00"])
            bawah_valid = True
            
        if M_atas["m00"] > 500:
            cx_atas = int(M_atas["m10"] / M_atas["m00"])
            atas_valid = True
            
        vx_out = 0.3  # Kecepatan dasar default
        vy_out = 0.0
        
        if bawah_valid and atas_valid:
            # Error Posisi (Proportional) -> Seberapa jauh garis dari tengah kamera
            error_posisi = (cx_bawah - lebar / 2.0) / (lebar / 2.0)
            
            # Error Arah (Derivative) -> Seberapa melenceng garis depan terhadap garis bawah
            error_arah = (cx_atas - cx_bawah) / (lebar / 2.0)
            
            # Gain Tuning (Sesuaikan di lapangan jika drone terlalu agresif/lembek)
            kp = 0.5  # Reaksi pergeseran 
            kd = 0.7  # Reaksi antisipasi tikungan
            
            vy_out = float((error_posisi * kp) + (error_arah * kd))
            
            # Pengereman otomatis: Semakin tajam tikungan, semakin lambat maju
            vx_out = max(0.15, 0.3 * (1.0 - abs(error_arah)))
            
        elif bawah_valid:
            # Fallback: Hanya kelihatan di bawah (Mendekati ujung garis)
            error_posisi = (cx_bawah - lebar / 2.0) / (lebar / 2.0)
            vy_out = float(error_posisi * 0.4)
            
        elif atas_valid:
            # Fallback: Garis terputus di bawah, tapi terlihat di depan (Gap/lubang di trek)
            error_posisi = (cx_atas - lebar / 2.0) / (lebar / 2.0)
            vy_out = float(error_posisi * 0.4)
            vx_out = 0.4  # Dipercepat sedikit untuk melompati gap
            
        else:
            # Kehilangan garis total
            vx_out = 0.0
            vy_out = 0.0
            
        return vx_out, vy_out

    waktu_mulai = time.time()
    while True:
        frame_bawah = kamera_bawah.ambil_frame()
        if frame_bawah is not None:
            # Bypass CP3 dan mencari ArUco akhir (CP4)
            if (time.time() - waktu_mulai) > waktu_buta_detik and deteksi_aruco(frame_bawah).terdeteksi: 
                print("[MISI] Line follower selesai, menemukan CP4 (ArUco).")
                break
            
            vx, vy_line = hitung_vektor_garis(frame_bawah)
        else:
            vx, vy_line = 0.0, 0.0

        # Menggabungkan respon line follower dengan obstacle avoidance (terowongan)
        vy_total = float(max(-KECEPATAN_KOREKSI_MAX, min(KECEPATAN_KOREKSI_MAX, vy_line + cek_terowongan_dan_koreksi(kamera_depan))))
        
        kirim_gerak_hold_alt(conn, telem, vx, vy_total, target_alt)
        time.sleep(LOOP_DT)
        
    kirim_kecepatan_body(conn, 0, 0, 0)
    time.sleep(0.5)

def reposisi_tengah_aruco_dan_utara(conn, telem, kamera_bawah, target_alt):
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

        cx, cy = hasil.info["pusat"][hasil.info["ids"][0]]
        offset_x = (cx - frame.shape[1] / 2.0) / (frame.shape[1] / 2.0)
        offset_y = (cy - frame.shape[0] / 2.0) / (frame.shape[0] / 2.0)

        if abs(offset_x) <= TOLERANSI_OFFSET_CENTER and abs(offset_y) <= TOLERANSI_OFFSET_CENTER: break

        vy = float(max(-KECEPATAN_KOREKSI_MAX, min(KECEPATAN_KOREKSI_MAX, offset_x * KP_LATERAL_TARGET)))
        vx = float(max(-KECEPATAN_KOREKSI_MAX, min(KECEPATAN_KOREKSI_MAX, -offset_y * KP_LATERAL_TARGET)))
        kirim_gerak_hold_alt(conn, telem, vx, vy, target_alt)
        if time.time() - t0 > 20.0: break
        time.sleep(LOOP_DT)
    yaw_absolut_closed_loop(conn, telem, target_deg=0.0)


# ==================== FUNGSI LANDING BIRU BARU ====================
def maju_cari_biru_bawah(conn, telem, kamera_bawah, jarak_target, target_alt):
    """
    Bergerak maju secara buta sejauh jarak_target, namun mengevaluasi kamera bawah
    secara konstan. Jika biru terdeteksi, pergerakan langsung diputus.
    """
    print(f"[MISI] Maju {jarak_target}m sambil menatap bawah mencari kotak biru...")
    start = telem.snapshot()
    x0, y0 = start['local_x'], start['local_y']
    
    # Kecepatan direndahkan sedikit (0.6 m/s) agar tidak overshoot saat kotak terdeteksi
    vx_cari = 0.6 

    while True:
        # Cek Kamera Bawah Prioritas Pertama
        frame_bawah = kamera_bawah.ambil_frame()
        if frame_bawah is not None:
            hasil = deteksi_kotak_biru(frame_bawah)
            if hasil.terdeteksi:
                print("[MISI] KOTAK BIRU TERDETEKSI! Hentikan laju maju.")
                kirim_kecepatan_body(conn, 0, 0, 0)
                return True

        # Terus Maju
        kirim_gerak_hold_alt(conn, telem, vx_cari, 0, target_alt)
        
        # Cek Batas Jarak
        pos = telem.snapshot()
        if math.hypot(pos['local_x'] - x0, pos['local_y'] - y0) >= jarak_target - TOLERANSI_JARAK:
            break
        time.sleep(LOOP_DT)
        
    kirim_kecepatan_body(conn, 0, 0, 0)
    time.sleep(0.5)
    return False

def centering_dan_landing_dari_bawah(conn, telem, kamera_bawah, target_alt):
    print(f"[MISI] Centering presisi (Kamera Bawah, alt={target_alt:.2f}) sebelum landing...")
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
            if time.time() - t0 > 15.0: 
                print("[MISI] Target biru hilang dari pandangan bawah. Memaksa landing di posisi ini.")
                break
            time.sleep(LOOP_DT)
            continue

        offset_x = hasil.info["offset_x_normalized"]
        offset_y = hasil.info["offset_y_normalized"]
        
        if abs(offset_x) <= TOLERANSI_OFFSET_CENTER and abs(offset_y) <= TOLERANSI_OFFSET_CENTER:
            print("[MISI] Drone presisi di atas target. Mengeksekusi Landing.")
            break

        vy = float(max(-KECEPATAN_KOREKSI_MAX, min(KECEPATAN_KOREKSI_MAX, offset_x * KP_LATERAL_TARGET)))
        vx = float(max(-KECEPATAN_KOREKSI_MAX, min(KECEPATAN_KOREKSI_MAX, -offset_y * KP_LATERAL_TARGET)))
        
        kirim_gerak_hold_alt(conn, telem, vx, vy, target_alt)
        
        if time.time() - t0 > 25.0: 
            print("[MISI] Timeout centering bawah, mendarat di posisi terakhir.")
            break
            
        time.sleep(LOOP_DT)
        
    landing_closed_loop(conn, telem)


# ==================== DAFTAR TAHAP MISI ====================
MISI_STEPS = [
    "Takeoff 1m",
    "CP1: Cari ArUco",
    "Maju 9m",
    "CP2: Cari ArUco",
    "Belok kiri 90 derajat",
    "Maju 6m",
    "CP3: Cari ArUco",
    "Naik 1.0m",
    "Line follower -> CP4",
    "Turun ke 1m",
    "Reposisi tengah ArUco + heading Utara",
    "Maju 30m",
    "Belok kiri 90 derajat",
    "Naik 7m",
    "Maju 16m & Cari Biru",
    "Centering & Landing Biru",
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

    conn = mavutil.mavlink_connection(MAVLINK_CONNECTION)
    conn.wait_heartbeat()

    telem = Telemetry()
    stop_event = threading.Event()
    threading.Thread(target=mavlink_reader_thread, args=(conn, telem, stop_event), daemon=True).start()
    threading.Thread(target=telemetry_ke_dashboard_thread, args=(telem, monitor, stop_event), daemon=True).start()

    conn.mav.request_data_stream_send(conn.target_system, conn.target_component, mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1)

    try:
        set_mode_guided(conn)
        arm_dan_tunggu(conn)

        monitor.set_tahap("Takeoff 1m")
        takeoff_closed_loop(conn, telem, TARGET_ALTITUDE)
        alt_target = TARGET_ALTITUDE   

        monitor.set_tahap("CP1: Cari ArUco")
        hover_cari_aruco(conn, telem, kamera_bawah, "CP1", alt_target)

        monitor.set_tahap("Maju 9m")
        maju_closed_loop_dengan_koreksi(conn, telem, kamera_depan, kamera_bawah, MAJU_1_JARAK, alt_target, cek_merah=True)

        monitor.set_tahap("CP2: Cari ArUco")
        hover_cari_aruco(conn, telem, kamera_bawah, "CP2", alt_target)

        monitor.set_tahap("Belok kiri 90 derajat")
        belok_closed_loop(conn, telem, YAW_BELOK_DERAJAT, arah='kiri')

        monitor.set_tahap("Maju 6m")
        maju_closed_loop_dengan_koreksi(conn, telem, kamera_depan, kamera_bawah, MAJU_2_JARAK, alt_target, cek_merah=False)

        monitor.set_tahap("CP3: Cari ArUco")
        hover_cari_aruco(conn, telem, kamera_bawah, "CP3", alt_target)

        monitor.set_tahap("Naik 1.0m")
        alt_target = naik_closed_loop(conn, telem, NAIK_TAMBAHAN_SEBELUM_LINE, alt_target)

        monitor.set_tahap("Line follower -> CP4")
        line_follower_hingga_aruco(conn, telem, kamera_depan, kamera_bawah, alt_target)

        monitor.set_tahap("Turun ke 1m")
        alt_target = ubah_altitude_closed_loop(conn, telem, TARGET_ALTITUDE)

        monitor.set_tahap("Reposisi tengah ArUco + heading Utara")
        reposisi_tengah_aruco_dan_utara(conn, telem, kamera_bawah, alt_target)

        # ---------------- FASE AKHIR PENDARATAN BIRU (LINEAR) ----------------
        
        monitor.set_tahap("Maju 30m")
        maju_closed_loop_dengan_koreksi(conn, telem, kamera_depan, kamera_bawah, 30.0, alt_target, cek_merah=False)

        monitor.set_tahap("Belok kiri 90 derajat")
        belok_closed_loop(conn, telem, 90.0, arah='kiri')

        monitor.set_tahap("Naik 7m")
        alt_target = naik_closed_loop(conn, telem, 7.0, alt_target)

        monitor.set_tahap("Maju 16m & Cari Biru")
        # Fungsi ini akan bergerak 4 meter lurus, namun langsung berhenti jika biru terdeteksi
        ketemu = maju_cari_biru_bawah(conn, telem, kamera_bawah, 16.0, alt_target)

        monitor.set_tahap("Centering & Landing Biru")
        if ketemu:
            centering_dan_landing_dari_bawah(conn, telem, kamera_bawah, alt_target)
        else:
            print("[MISI] PERINGATAN Kritis: Biru tidak ditemukan setelah menyisir 16m. Landing darurat.")
            landing_closed_loop(conn, telem)

        monitor.set_tahap("Selesai")
        print("[MISI] Misi selesai.")

    except KeyboardInterrupt:
        print("[MISI] Dihentikan manual, landing darurat...")
        landing_closed_loop(conn, telem)

    finally:
        stop_event.set()
        executor.shutdown()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
