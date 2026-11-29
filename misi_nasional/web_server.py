#!/usr/bin/env python3
"""
Modul WEB SERVER (dashboard monitoring) — DIPISAH dari file kontrol misi
supaya file kontrol tetap ringkas dan gampang diotak-atik tanpa harus
mikirin logika Flask/streaming di tempat yang sama.

Cara pakai di file misi utama:
    from web_server import MonitorState, start_web_server

    monitor = MonitorState(daftar_tahapan_misi)   # list nama tahapan (opsional)
    start_web_server(monitor, port=5000)           # non-blocking, thread terpisah

    # dipanggil dari mana saja selama misi:
    monitor.set_tahap("Maju 9 meter")
    monitor.set_telemetry(alt=1.0, yaw=90.0, armed=True)
    # frame kamera diisi OTOMATIS oleh KameraSubscriber di file misi utama
    # (lihat parameter monitor= di konstruktor KameraSubscriber)

Buka http://<ip-companion-computer>:5000 di browser buat lihat dashboard
(kamera depan, kamera bawah, radar LiDAR, daftar tahap misi, telemetry).
"""

import threading
import time
import math

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string


# ============================================================
# STATE BERSAMA (ditulis oleh file misi utama, dibaca oleh Flask app)
# ============================================================
class MonitorState:
    def __init__(self, daftar_tahapan=None):
        self.lock = threading.Lock()
        self.frame_depan = None
        self.frame_bawah = None
        self.lidar_ranges = []
        self.lidar_angle_min = 0.0
        self.lidar_angle_increment = 0.0
        self.lidar_range_max = 6.0
        self.daftar_tahapan = daftar_tahapan or []
        self.tahap_sekarang = ""
        self.telemetry = {}

    def set_frame(self, kamera, frame):
        with self.lock:
            if kamera == "depan":
                self.frame_depan = frame
            elif kamera == "bawah":
                self.frame_bawah = frame

    def get_frame(self, kamera):
        with self.lock:
            f = self.frame_depan if kamera == "depan" else self.frame_bawah
            return None if f is None else f.copy()

    def set_lidar(self, ranges, angle_min, angle_increment, range_max):
        with self.lock:
            self.lidar_ranges = list(ranges)
            self.lidar_angle_min = angle_min
            self.lidar_angle_increment = angle_increment
            self.lidar_range_max = range_max

    def get_lidar(self):
        with self.lock:
            return (list(self.lidar_ranges), self.lidar_angle_min,
                    self.lidar_angle_increment, self.lidar_range_max)

    def set_tahap(self, nama_tahap):
        with self.lock:
            self.tahap_sekarang = nama_tahap

    def set_telemetry(self, **kwargs):
        with self.lock:
            self.telemetry.update(kwargs)

    def get_status(self):
        with self.lock:
            return {
                "tahap_sekarang": self.tahap_sekarang,
                "daftar_tahapan": self.daftar_tahapan,
                "telemetry": dict(self.telemetry),
            }


# ============================================================
# RENDER RADAR LIDAR (polar), pakai OpenCV saja (tanpa matplotlib)
# ============================================================
def _render_radar_lidar(ranges, angle_min, angle_increment, range_max, ukuran=420):
    img = np.zeros((ukuran, ukuran, 3), dtype=np.uint8)
    pusat = (ukuran // 2, ukuran // 2)
    radius_maks = ukuran // 2 - 20

    for frac in (0.33, 0.66, 1.0):
        cv2.circle(img, pusat, int(radius_maks * frac), (40, 40, 40), 1)
    cv2.line(img, pusat, (pusat[0], pusat[1] - radius_maks), (60, 60, 60), 1)  # arah depan = atas

    if ranges and range_max > 0:
        for i, r in enumerate(ranges):
            if r <= 0 or r >= range_max or math.isinf(r) or math.isnan(r):
                continue
            sudut = angle_min + i * angle_increment
            skala = min(r / range_max, 1.0) * radius_maks
            x = pusat[0] + skala * math.sin(sudut)
            y = pusat[1] - skala * math.cos(sudut)
            warna = (0, 0, 255) if r < 1.0 else (0, 255, 0)
            cv2.circle(img, (int(x), int(y)), 2, warna, -1)

    cv2.circle(img, pusat, 5, (255, 255, 255), -1)
    cv2.putText(img, f"max {range_max:.1f}m", (10, ukuran - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    return img


# ============================================================
# FLASK APP
# ============================================================
_HTML_DASHBOARD = """
<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <title>Dashboard Monitoring Misi Drone</title>
  <style>
    body { background:#111; color:#eee; font-family: sans-serif; margin:0; padding:16px; }
    h1 { font-size:18px; }
    .grid { display:flex; flex-wrap:wrap; gap:16px; }
    .kotak { background:#1c1c1c; border-radius:8px; padding:8px; }
    img { max-width:420px; display:block; border-radius:4px; }
    .tahapan { list-style:none; padding:0; font-size:14px; }
    .tahapan li { padding:4px 8px; border-radius:4px; margin-bottom:2px; }
    .tahapan li.aktif { background:#2d5a2d; font-weight:bold; }
    #telemetry { font-size:13px; white-space:pre; }
  </style>
</head>
<body>
  <h1>Dashboard Monitoring Misi Drone</h1>
  <div class="grid">
    <div class="kotak"><b>Kamera Depan</b><br><img src="/video/depan"></div>
    <div class="kotak"><b>Kamera Bawah</b><br><img src="/video/bawah"></div>
    <div class="kotak"><b>LiDAR</b><br><img src="/video/lidar"></div>
    <div class="kotak" style="min-width:260px;">
      <b>Tahap Misi</b>
      <ul class="tahapan" id="daftar-tahapan"></ul>
      <b>Telemetry</b>
      <div id="telemetry"></div>
    </div>
  </div>
  <script>
    async function perbarui() {
      const res = await fetch('/status');
      const data = await res.json();
      const ul = document.getElementById('daftar-tahapan');
      ul.innerHTML = '';
      data.daftar_tahapan.forEach((nama) => {
        const li = document.createElement('li');
        li.textContent = nama;
        if (nama === data.tahap_sekarang) li.className = 'aktif';
        ul.appendChild(li);
      });
      document.getElementById('telemetry').textContent =
        JSON.stringify(data.telemetry, null, 2);
    }
    setInterval(perbarui, 1000);
    perbarui();
  </script>
</body>
</html>
"""


def _buat_flask_app(monitor: MonitorState):
    app = Flask(__name__)

    def _stream_kamera(kamera):
        while True:
            frame = monitor.get_frame(kamera)
            if frame is None:
                frame = np.zeros((240, 320, 3), dtype=np.uint8)
                cv2.putText(frame, "belum ada frame", (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
            ok, buf = cv2.imencode('.jpg', frame)
            if ok:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            time.sleep(0.1)

    def _stream_lidar():
        while True:
            ranges, amin, ainc, rmax = monitor.get_lidar()
            img = _render_radar_lidar(ranges, amin, ainc, rmax)
            ok, buf = cv2.imencode('.jpg', img)
            if ok:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            time.sleep(0.15)

    @app.route('/')
    def index():
        return render_template_string(_HTML_DASHBOARD)

    @app.route('/video/depan')
    def video_depan():
        return Response(_stream_kamera('depan'), mimetype='multipart/x-mixed-replace; boundary=frame')

    @app.route('/video/bawah')
    def video_bawah():
        return Response(_stream_kamera('bawah'), mimetype='multipart/x-mixed-replace; boundary=frame')

    @app.route('/video/lidar')
    def video_lidar():
        return Response(_stream_lidar(), mimetype='multipart/x-mixed-replace; boundary=frame')

    @app.route('/status')
    def status():
        return jsonify(monitor.get_status())

    return app


def start_web_server(monitor: MonitorState, host='0.0.0.0', port=5000):
    """Jalankan Flask app di thread terpisah (non-blocking). Panggil sekali di file misi utama."""
    app = _buat_flask_app(monitor)

    def _jalan():
        app.run(host=host, port=port, threaded=True, use_reloader=False, debug=False)

    t = threading.Thread(target=_jalan, daemon=True)
    t.start()
    print(f"[WEB] Dashboard monitoring jalan di http://{host}:{port}")
    return t
