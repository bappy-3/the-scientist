"""A pendulum, simulated from Newton's second law. No formula for the period
appears here; the kernel has to find it, and to notice what does not matter."""
import math

VARIABLES = {"length": (0.2, 3.0), "gravity": (1.6, 25.0), "mass": (0.1, 5.0)}
OUTPUT = "period"


def experiment(length, gravity, mass):
    angle, speed, t, dt = 0.05, 0.0, 0.0, 0.0005

    def pull(a):
        force = -mass * gravity * math.sin(a)
        return force / (mass * length)

    while angle > 0:                       # a quarter swing (velocity Verlet)
        half = speed + 0.5 * dt * pull(angle)
        previous, angle = angle, angle + dt * half
        speed = half + 0.5 * dt * pull(angle)
        t += dt
    t -= dt * (-angle) / (previous - angle)
    return 4 * t
