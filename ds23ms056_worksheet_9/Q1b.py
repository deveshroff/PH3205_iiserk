import numpy as np
import matplotlib.pyplot as plt

#Q1
Nx      = 250      # Number of spatial grid points
x_min   = -40.0
x_max   =  40.0
L       = x_max - x_min
dx      = L / Nx

x = np.linspace(x_min, x_max, Nx, endpoint=False)
dk = 2.0 * np.pi / L
k_vals = np.fft.fftfreq(Nx, d=dx) * 2.0 * np.pi

def square_wave(x, a):
    wave = np.zeros_like(x)
    mask = (x>= -abs(a)/2) & (x <= abs(a)/2)
    wave[mask] = 1
    return wave

double_slit = square_wave(x,5) - square_wave(x,1)
fft_ds = np.fft.fft(double_slit)
plt.plot(x,double_slit, label = "Double Slit")
plt.legend()
plt.xlim(-10,10)
plt.show()

plt.plot(abs(k_vals), abs(fft_ds), label = "FFT of Double Slit")
plt.legend()
plt.show()