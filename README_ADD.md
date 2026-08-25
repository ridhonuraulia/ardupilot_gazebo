## INDONESIA
# ArduPilot Gazebo Integration & Research Notes

Repositori ini berisi dokumentasi, eksperimen, dan kode latihan simulasi menggunakan **ArduPilot** dan **Gazebo Harmonic/Garden** (ROS 2 Bridge). Repositori ini dikelola sebagai bagian dari kegiatan riset internal, dokumentasi teknis, serta sarana pengasahan **logika pemrograman** anggota **UKM Robotika Universitas Negeri Padang (UNP)**.

> ⚠️ **Pernyataan Penyangkalan (Disclaimer):**
> - Projek ini **murni bertujuan untuk latihan logika pemrograman, simulasi kontrol, dan pemrosesan sensor** dalam lingkup riset internal.
> - **Aset Denah / Map:** Desain denah lapangan/map simulasi yang digunakan dalam repositori ini diadaptasi dari spesifikasi perlombaan **VTOL Kontes Robot Terbang Indonesia (KRTI) 2026**. Hak cipta dan kepemilikan desain asli arena tetap melekat pada pihak penyelenggara KRTI.
> - Map yang ada pada repositori ini bersifat *unofficial* (tidak resmi) dan dimodifikasi semata-mata untuk kebutuhan uji coba algoritma navigasi.

---

## 📌 Fitur & Modifikasi Utama

1. **Custom Maze / Arena Latihan:**
   - Pembuatan beberapa model *maze* (labirin/rintangan) *unofficial* untuk menguji logika penghindaran halangan (*obstacle avoidance*) dan *path planning*.
2. **Modifikasi Model Robot (Multirotor/VTOL):**
   - Penambahan dan konfigurasi sensor aktuator kustom pada *frame* drone (Iris/VTOL).
   - Integrasi Dual-LiDAR (Samping Kiri & Kanan) untuk deteksi dinding/dinding labirin.
   - Integrasi Kamera Optik (Depan & Bawah) untuk penjejak visual (*visual tracking/landing zone*).

---

## 🛠️ Prasyarat System

- **OS:** Ubuntu 22.04 LTS (Jammy Jellyfish)
- **ROS 2:** ROS 2 Humble / Jazzy
- **Simulator:** Gazebo Harmonic / Garden
- **ArduPilot:** ArduCopter / ArduVTOL SITL
- **Bridge Package:** `ros_gz_bridge`

---

## 🚀 Panduan Menjalankan Sensor Bridge (ROS 2 <-> Gazebo)

Untuk menghubungkan data sensor dari Gazebo ke *topic* ROS 2, gunakan paket `ros_gz_bridge` dengan parameter berikut.

### 1. Jembatan Dual LiDAR (Samping Kiri & Kanan)

Menghubungkan sensor LiDAR di sisi kiri dan kanan kendaraan ke ROS 2:

```bash
ros2 run ros_gz_bridge parameter_bridge \
  /iris/lidar_left/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan \
  /iris/lidar_right/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan
2. Jembatan Multi-Sensor (Kamera Depan, Kamera Bawah, & LiDAR Utama)
Menghubungkan stream gambar dari kamera depan, kamera bawah, serta sensor LiDAR utama:

Bash
ros2 run ros_gz_bridge parameter_bridge \
  /camera/front/image@sensor_msgs/msg/Image[gz.msgs.Image \
  /camera/bottom/image@sensor_msgs/msg/Image[gz.msgs.Image \
  /lidar/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan





## english

# ArduPilot Gazebo Integration & Research Notes

This repository contains documentation, technical experiments, and simulation code using **ArduPilot** and **Gazebo Harmonic/Garden** (ROS 2 Bridge). It serves as an internal research log and a practical framework for testing **program logic and autonomous navigation algorithms** for the **Universitas Negeri Padang (UNP) Robotics Team**.

> ⚠️ **Disclaimer:**
> - This project is created **solely for educational, research, and program logic exercise purposes**.
> - **Map / Arena Asset:** The simulation arena layout included in this repository is adapted from the specifications of the **VTOL Kontes Robot Terbang Indonesia (KRTI) 2026** competition. All original copyrights and design rights belonging to the KRTI organizing committee are hereby acknowledged.
> - The maps in this repository are **unofficial** custom builds, designed strictly for local algorithm verification and obstacle avoidance tests.

---

## 📌 Key Features & Modifications

1. **Custom Unofficial Maze Environments:**
   - Unofficial maze models developed to evaluate path planning and real-time obstacle avoidance logic.
2. **Customized Vehicle Models (Multirotor/VTOL):**
   - Modified airframe configurations (Iris/VTOL) integrated with custom sensor payloads.
   - Dual-side LiDAR setups (Left & Right) for wall distance estimation within maze scenarios.
   - Optical camera modules (Front & Bottom) for visual target tracking and precision landing pipelines.

---

## 🛠️ System Prerequisites

- **OS:** Ubuntu 22.04 LTS (Jammy Jellyfish)
- **ROS 2:** ROS 2 Humble / Jazzy
- **Simulator:** Gazebo Harmonic / Garden
- **Autopilot:** ArduCopter / ArduVTOL SITL
- **Bridge Package:** `ros_gz_bridge`

---

## 🚀 Sensor Bridge Execution Guide (ROS 2 <-> Gazebo)

To bridge simulated sensor topics from Gazebo into the ROS 2 ecosystem, execute `ros_gz_bridge` with the corresponding parameter bridges:

### 1. Dual LiDAR Bridge (Left & Right Sensors)

Bridges side-facing LiDAR sensors mounted on the vehicle frame:

```bash
ros2 run ros_gz_bridge parameter_bridge \
  /iris/lidar_left/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan \
  /iris/lidar_right/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan


2. Multi-Sensor Bridge (Front Camera, Bottom Camera, & Primary LiDAR)
Bridges visual streams from both forward and downward-facing cameras alongside the primary LiDAR topic:

Bash
ros2 run ros_gz_bridge parameter_bridge \
  /camera/front/image@sensor_msgs/msg/Image[gz.msgs.Image \
  /camera/bottom/image@sensor_msgs/msg/Image[gz.msgs.Image \
  /lidar/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan
