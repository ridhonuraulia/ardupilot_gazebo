#!/usr/bin/env python3
"""
=====================================================================
MISI: Takeoff 1m -> Maju 9m -> Belok KIRI 90° (closed-loop) -> Maju 9m -> Landing
=====================================================================
- Kontrol drone via pymavlink (ArduCopter, GUIDED mode)
- Obstacle avoidance via LiDAR ROS 2 topic /lidar/scan (sensor_msgs/LaserScan)

Arsitektur mengikuti pola misi KRTI sebelumnya:
- 1 thread pembaca MAVLink (satu-satunya pemanggil recv_match())
- Telemetry bersama dilindungi threading.Lock
- Kontrol kecepatan pakai SET_POSITION_TARGET_LOCAL_NED (frame BODY_OFFSET_NED)
- Closed-loop yaw pakai MAV_CMD_CONDITION_YAW + konfirmasi ATTITUDE
- Closed-loop jarak pakai integrasi posisi LOCAL_POSITION_NED
- Closed-loop altitude pakai GLOBAL_POSITION_INT.relative_alt
- Loop timing berbasis elapsed-time (bukan sleep tetap) agar tidak timeout GUIDED
=====================================================================
"""

import time
import math
import threading
import sys

from pymavlink import mavutil

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

# ==================== KONFIGURASI ====================
MAVLINK_CONNECTION = 'udp:127.0.0.1:14550'   # sesuaikan: SITL / /dev/ttyACM0 / dst

TARGET_ALTITUDE = 1.0        # meter, ketinggian takeoff
MAJU_1_JARAK = 9.0           # meter, segmen maju pertama
YAW_BELOK_DERAJAT = 90.0     # derajat, belok KIRI (counter-clockwise)
MAJU_2_JARAK = 9.0           # meter, segmen maju kedua

KECEPATAN_MAJU = 1.0         # m/s
YAW_RATE_DEG_S = 25.0        # derajat/detik saat berputar

# --- Parameter LiDAR (topik ROS 2) ---
LIDAR_TOPIC = '/lidar/scan'
JARAK_AMAN = 1.0              # meter, jarak minimum aman ke rintangan di depan
SUDUT_DEPAN_DEG = 20.0        # sektor +-20 derajat di sekitar 0 rad dianggap "depan"
                               # NOTE: sesuaikan offset sudut ini jika mounting LiDAR
                               # tidak menghadap 0 rad = depan drone (lihat catatan RPLIDAR)
TIMEOUT_HALANGAN = 15.0       # detik, jika rintangan tidak hilang -> abort & landing darurat

# --- Toleransi closed-loop ---
TOLERANSI_JARAK = 0.3         # meter
TOLERANSI_YAW = 3.0           # derajat
TOLERANSI_ALT = 0.15          # meter

LOOP_HZ = 10.0
LOOP_DT = 1.0 / LOOP_HZ


# ==================== TELEMETRY BERSAMA ====================
class Telemetry:
    """Menyimpan data telemetry terbaru dari drone, dilindungi Lock."""

    def __init__(self):
        self.lock = threading.Lock()
        self.rel_alt = 0.0          # meter (GLOBAL_POSITION_INT.relative_alt)
        self.local_x = 0.0          # meter (LOCAL_POSITION_NED)
        self.local_y = 0.0
        self.local_z = 0.0
        self.yaw_deg = 0.0          # derajat 0-360 (ATTITUDE.yaw)
        self.armed = False
        self.mode = None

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
                yaw = math.degrees(msg.yaw)
                self.yaw_deg = yaw % 360.0
            elif mtype == 'HEARTBEAT':
                self.armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)

    def snapshot(self):
        with self.lock:
            return dict(
                rel_alt=self.rel_alt,
                local_x=self.local_x,
                local_y=self.local_y,
                yaw_deg=self.yaw_deg,
                armed=self.armed,
            )


def mavlink_reader_thread(conn, telem, stop_event):
    """Satu-satunya thread yang memanggil recv_match()."""
    while not stop_event.is_set():
        msg = conn.recv_match(blocking=True, timeout=1.0)
        if msg is None:
            continue
        telem.update_from_msg(msg)


# ==================== NODE LIDAR (ROS 2) ====================
class LidarMonitor(Node):
    """Memantau /lidar/scan dan menghitung jarak minimum di sektor depan."""

    def __init__(self):
        super().__init__('lidar_obstacle_monitor')
        self.lock = threading.Lock()
        self.min_depan = float('inf')
        self.create_subscription(LaserScan, LIDAR_TOPIC, self._callback, 10)

    def _callback(self, msg: LaserScan):
        sudut_batas = math.radians(SUDUT_DEPAN_DEG)
        jarak_min = float('inf')

        for i, r in enumerate(msg.ranges):
            if r <= msg.range_min or r >= msg.range_max:
                continue
            sudut = msg.angle_min + i * msg.angle_increment
            # normalisasi ke -pi..pi supaya "depan" (0 rad) terdeteksi benar
            sudut_norm = math.atan2(math.sin(sudut), math.cos(sudut))
            if -sudut_batas <= sudut_norm <= sudut_batas:
                jarak_min = min(jarak_min, r)

        with self.lock:
            self.min_depan = jarak_min

    def jarak_depan(self):
        with self.lock:
            return self.min_depan


# ==================== FUNGSI-FUNGSI KONTROL MAVLINK ====================
def kirim_kecepatan_body(conn, vx, vy, vz):
    """Kirim SET_POSITION_TARGET_LOCAL_NED, kontrol kecepatan saja, frame BODY_OFFSET_NED."""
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
        0,
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
        type_mask,
        0, 0, 0,        # posisi (diabaikan)
        vx, vy, vz,     # kecepatan (m/s)
        0, 0, 0,        # akselerasi (diabaikan)
        0, 0            # yaw, yaw_rate (diabaikan)
    )


def set_mode_guided(conn):
    mode_id = conn.mode_mapping()['GUIDED']
    conn.mav.set_mode_send(
        conn.target_system,
        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        mode_id
    )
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
        mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
        0, 0, 0, 0, 0, 0, 0, target_alt
    )
    t_start = time.time()
    while True:
        alt = telem.snapshot()['rel_alt']
        if alt >= target_alt - TOLERANSI_ALT:
            print(f"[MISI] Takeoff selesai, altitude={alt:.2f} m")
            break
        if time.time() - t_start > 20.0:
            print("[MISI] PERINGATAN: timeout menunggu takeoff, lanjut mission tetap.")
            break
        time.sleep(LOOP_DT)


def cek_dan_tunggu_halangan(lidar_node, conn, telem):
    """
    Cek LiDAR. Jika ada halangan di depan (< JARAK_AMAN), tahan posisi (vx=0)
    sampai jalur aman lagi. Jika halangan menetap > TIMEOUT_HALANGAN -> landing darurat.
    Return True jika aman lanjut, False jika sudah landing darurat (mission dihentikan).
    """
    jarak = lidar_node.jarak_depan()
    if jarak > JARAK_AMAN:
        return True

    print(f"[LIDAR] Halangan terdeteksi di depan ({jarak:.2f} m < {JARAK_AMAN} m). Menahan posisi...")
    t_mulai_tahan = time.time()
    while True:
        kirim_kecepatan_body(conn, 0, 0, 0)
        rclpy.spin_once(lidar_node, timeout_sec=0.05)
        jarak = lidar_node.jarak_depan()
        if jarak > JARAK_AMAN:
            print("[LIDAR] Jalur sudah aman, melanjutkan misi.")
            return True
        if time.time() - t_mulai_tahan > TIMEOUT_HALANGAN:
            print("[LIDAR] Halangan tidak hilang, ABORT MISI -> landing darurat.")
            landing_closed_loop(conn, telem)
            return False
        time.sleep(LOOP_DT)


def maju_closed_loop(conn, telem, lidar_node, jarak_target):
    print(f"[MISI] Maju {jarak_target} m...")
    start = telem.snapshot()
    x0, y0 = start['local_x'], start['local_y']

    while True:
        if not cek_dan_tunggu_halangan(lidar_node, conn, telem):
            return False  # misi diabort (sudah landing)

        kirim_kecepatan_body(conn, KECEPATAN_MAJU, 0, 0)
        rclpy.spin_once(lidar_node, timeout_sec=0.0)

        pos = telem.snapshot()
        dx = pos['local_x'] - x0
        dy = pos['local_y'] - y0
        jarak_tempuh = math.hypot(dx, dy)

        if jarak_tempuh >= jarak_target - TOLERANSI_JARAK:
            print(f"[MISI] Jarak tempuh {jarak_tempuh:.2f} m, target tercapai.")
            break
        time.sleep(LOOP_DT)

    kirim_kecepatan_body(conn, 0, 0, 0)  # stop
    time.sleep(0.5)
    return True


def selisih_sudut(a, b):
    """Selisih sudut terpendek (derajat), hasil di rentang -180..180."""
    d = (a - b + 180) % 360 - 180
    return d


def belok_closed_loop(conn, telem, derajat, arah='kiri'):
    """
    arah='kiri' -> counter-clockwise (heading berkurang)
    arah='kanan' -> clockwise (heading bertambah)
    """
    direction = -1 if arah == 'kiri' else 1
    yaw_awal = telem.snapshot()['yaw_deg']
    yaw_target = (yaw_awal + direction * derajat) % 360.0

    print(f"[MISI] Belok {arah} {derajat} derajat (dari {yaw_awal:.1f} -> {yaw_target:.1f})...")

    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_CMD_CONDITION_YAW,
        0,
        derajat,          # param1: target angle (magnitude)
        YAW_RATE_DEG_S,   # param2: yaw speed deg/s
        direction,        # param3: direction (-1 ccw/kiri, 1 cw/kanan)
        1,                # param4: relative (1 = relatif terhadap heading sekarang)
        0, 0, 0
    )

    t_start = time.time()
    while True:
        yaw_now = telem.snapshot()['yaw_deg']
        selisih = abs(selisih_sudut(yaw_now, yaw_target))
        if selisih <= TOLERANSI_YAW:
            print(f"[MISI] Belok selesai, heading={yaw_now:.1f} derajat")
            break
        if time.time() - t_start > 15.0:
            print("[MISI] PERINGATAN: timeout menunggu belok, lanjut mission tetap.")
            break
        time.sleep(LOOP_DT)


def landing_closed_loop(conn, telem):
    print("[MISI] Landing...")
    mode_id = conn.mode_mapping()['LAND']
    conn.mav.set_mode_send(
        conn.target_system,
        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        mode_id
    )
    t_start = time.time()
    while True:
        st = telem.snapshot()
        if not st['armed']:
            print("[MISI] Drone sudah landing dan disarm.")
            break
        if time.time() - t_start > 30.0:
            print("[MISI] PERINGATAN: timeout menunggu landing/disarm.")
            break
        time.sleep(LOOP_DT)


# ==================== MAIN ====================
def main():
    # --- Inisialisasi ROS 2 & LiDAR monitor ---
    rclpy.init()
    lidar_node = LidarMonitor()

    # --- Koneksi MAVLink ---
    print(f"[MISI] Menghubungkan ke {MAVLINK_CONNECTION}...")
    conn = mavutil.mavlink_connection(MAVLINK_CONNECTION)
    conn.wait_heartbeat()
    print(f"[MISI] Heartbeat diterima dari sistem {conn.target_system}, komponen {conn.target_component}")

    telem = Telemetry()
    stop_event = threading.Event()
    reader = threading.Thread(target=mavlink_reader_thread, args=(conn, telem, stop_event), daemon=True)
    reader.start()

    # minta stream data (rate telemetry) agar posisi/attitude update rutin
    conn.mav.request_data_stream_send(
        conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1
    )

    try:
        set_mode_guided(conn)
        arm_dan_tunggu(conn)
        takeoff_closed_loop(conn, telem, TARGET_ALTITUDE)

        if not maju_closed_loop(conn, telem, lidar_node, MAJU_1_JARAK):
            return  # sudah diabort + landing di dalam fungsi

        belok_closed_loop(conn, telem, YAW_BELOK_DERAJAT, arah='kiri')

        if not maju_closed_loop(conn, telem, lidar_node, MAJU_2_JARAK):
            return

        landing_closed_loop(conn, telem)
        print("[MISI] Misi selesai.")

    except KeyboardInterrupt:
        print("[MISI] Dihentikan manual, landing darurat...")
        landing_closed_loop(conn, telem)

    finally:
        stop_event.set()
        reader.join(timeout=2.0)
        lidar_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
