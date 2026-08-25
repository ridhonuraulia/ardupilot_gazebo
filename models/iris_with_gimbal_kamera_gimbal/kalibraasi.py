import pymavlink.dialects.v20.mavutil as mavutil
import time

master = mavutil.mavlink_connection('127.0.0.1:14550')

print("Menunggu heartbeat...")
master.wait_heartbeat()

# **SKIP ARM, langsung SET MODE**
print("Set mode ke GUIDED...")
master.set_mode('GUIDED')
time.sleep(1)

# **LANGSUNG TERBANG tanpa arm**
print("Takeoff...")
master.mav.command_long_send(
    master.target_system,
    master.target_component,
    mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
    0,
    0, 0, 0, 0, 0, 0, 2  # altitude 2m
)

time.sleep(5)
print("Landing...")
master.set_mode('LAND')
time.sleep(3)
