from pymavlink import mavutil
import pygame

pygame.init()
joystick = pygame.joystick.Joystick(0)
joystick.init()

# Hubungkan ke ArduPilot SITL
master = mavutil.mavlink_connection('udpin:127.0.0.1:14550')

# Kirim loop manual control (x, y, z, r, buttons)
# Diimplementasikan sesuai pembacaan sumbu pygame ke format MAVLink MANUAL_CONTROL
