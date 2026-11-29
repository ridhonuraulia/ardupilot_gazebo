import time
import pygame
from pymavlink import mavutil

# --- 1. INISIALISASI PYGAME ---
pygame.init()
pygame.joystick.init()

if pygame.joystick.get_count() == 0:
    print("[ERROR] No USB Transmitter / Joystick detected!")
    exit()

joystick = pygame.joystick.Joystick(0)
joystick.init()
print(f"[INFO] Transmitter Detected: {joystick.get_name()}")

# --- 2. KONEKSI PYMAVLINK ---
print("[INFO] Connecting to SITL...")
master = mavutil.mavlink_connection('udp:127.0.0.1:14550')
master.wait_heartbeat()
print(f"[INFO] Connected to System {master.target_system}, Component {master.target_component}")

# --- HELPER FUNCTIONS ---
def scale_axis_to_pwm(axis_val, invert=False):
    """ Dikonversi ke skala PWM 1000 - 2000. Parameter invert untuk membalik arah stik """
    if invert:
        axis_val = -axis_val
    return int(1500 + (axis_val * 500))

def set_mode(mode_name):
    if mode_name not in master.mode_mapping():
        print(f"[WARN] Unknown mode: {mode_name}")
        return
    mode_id = master.mode_mapping()[mode_name]
    master.mav.set_mode_send(
        master.target_system,
        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        mode_id
    )
    print(f"[ACTION] Flight Mode Changed To -> {mode_name}")

def set_arm_state(arm_bool):
    param1 = 1 if arm_bool else 0
    master.mav.command_long_send(
        master.target_system,
        master.target_component,
        mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
        0,
        param1, 0, 0, 0, 0, 0, 0
    )
    status_str = "ARMING" if arm_bool else "DISARMING"
    print(f"[ACTION] Command Sent -> {status_str}")

current_mode = None
is_armed_state = None

print("[INFO] Controller Loop Started. Press Ctrl+C to stop.")

try:
    while True:
        pygame.event.pump()

        # ====================================================
        # PEMBAGIAN STIK (ROLL & PITCH DIINVERSI JIKA KEBALIK)
        # ====================================================
        # Set invert=True untuk membalik arah stik yang terbalik
        roll_pwm     = scale_axis_to_pwm(joystick.get_axis(1), invert=False)  # Dibalik jika Roll terbalik
        pitch_pwm    = scale_axis_to_pwm(joystick.get_axis(0), invert=True)  # Dibalik (Pygame Y axis bernilai negatif ke atas)
        throttle_pwm = scale_axis_to_pwm(joystick.get_axis(2), invert=False)
        yaw_pwm      = scale_axis_to_pwm(joystick.get_axis(3), invert=False)

        # Sakelar CH5 dan CH6
        ch5_pwm = scale_axis_to_pwm(joystick.get_axis(4), invert=False)
        ch6_pwm = scale_axis_to_pwm(joystick.get_axis(5), invert=False)

        # ==========================================
        # LOGIKA SAKELAR CH5 (FLIGHT MODE)
        # ==========================================
        target_mode = None
        
        if ch5_pwm <= 1150:
            target_mode = 'GUIDED'  # Catatan: Akan ke CIRCLE jika tidak ada perintah waypoint/lokasi
        elif 1350 <= ch5_pwm <= 1650:
            target_mode = 'LOITER'
        elif ch5_pwm >= 1850:
            target_mode = 'STABILIZE'

        if target_mode and target_mode != current_mode:
            set_mode(target_mode)
            current_mode = target_mode

        # ==========================================
        # LOGIKA SAKELAR CH6 (ARM / DISARM)
        # ==========================================
        target_arm = None
        
        if ch6_pwm <= 1150:
            target_arm = False  # DISARM
        elif ch6_pwm >= 1850:
            target_arm = True   # ARM

        if target_arm is not None and target_arm != is_armed_state:
            set_arm_state(target_arm)
            is_armed_state = target_arm

        # ==========================================
        # KIRIM RAW RC OVERRIDE
        # ==========================================
        master.mav.rc_channels_override_send(
            master.target_system,
            master.target_component,
            roll_pwm,
            pitch_pwm,
            throttle_pwm,
            yaw_pwm,
            ch5_pwm,
            ch6_pwm,
            0, 0
        )

        time.sleep(0.02)  # ~50Hz

except KeyboardInterrupt:
    print("\n[INFO] Program stopped by user.")
    pygame.quit()
