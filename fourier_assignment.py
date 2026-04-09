import numpy as np
import matplotlib.pyplot as plt
import math


# -------------------------------------------------------------
# -- Part 1: Fourier Coefficients for an Analytical Function --
# -------------------------------------------------------------

# definitions
pi = math.pi
L = 2 * pi 
x = np.linspace(0, L, 1000)

# defining function 
def f(x):

# -- various testing functions 
#    return x
#    return x**2
#    return np.sin(x)
#    return 4 + 3 * np.sin(2.5 * x)
    return np.sin(x) + 0.5 * np.cos(3 * x)

y = f(x)

# numerical approximation of the integral using the trapezoidal rule for a0
integral = np.trapezoid
a0 = (1/L) * integral(y, x)


# --- Computing A and B for each mode N  ----
N = 10
A = [] 
B = []

# when using range, need to use N+1 in order to include N
for n in range (1, N + 1):
    omega_n = 1/L * (2 * pi * n)

    # multiply with sin/cos and integrate to measure how much this mode is in the signal
    An = 2/L * integral((y * np.sin(omega_n * x)), x)
    Bn = 2/L * integral((y * np.cos(omega_n * x)), x)

    A.append(An)
    B.append(Bn)


print("a0 =", a0)
print("A =", A)
print("B =", B)


# --- Reconstructing the Fourier approximation -------------
# reconstructing the function as a sum of sin and cos waves

# creating an array of the same length as x, filled with a0 (the constant term)
fN = np.full_like(x, a0)

# adding the sin and cos waves for each mode n to the array 
for n in range(1, N + 1):
    omega_n = 1/L * (2 * pi * n)
    
    # python arrays start at zero, so have to use n-1
    fN += A[n-1] * np.sin(omega_n * x)
    fN += B[n-1] * np.cos(omega_n * x)


# --- Plotting original function & reconstructed approximation --- 
plt.figure()
plt.title("Fourier approximation of analytical function for f(x) = sin(x) + 0.5 * cos(3x)")
plt.plot(x, y, label="Original function f(x)")
plt.plot(x, fN, label="Fourier approximation fN(x)")
plt.legend()
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.show()




# -----------------------------------------------------------------
# -- Part 2: Fourier Coefficients from Discrete Time-Series Data --
# -----------------------------------------------------------------

L_data = 2 * pi
N_data = 10

# number of samples
n_points = 1000

# compute data point spacing dx
dx = L_data / n_points

# --- Creating the discrete x points for my data set
# using np.arange to fix spacing 
x_data = np.arange(0, L_data, dx)

# --- Creating sample values using the function f(x) = 2 + sin(x) + 0.5 * cos(3x) and adding noise
# setting random seed for reproducible output
np.random.seed(171290)
noise = 0.3 * np.random.randn(len(x_data))
f_data = 2 + np.sin(x_data) + 0.5 * np.cos(3 * x_data) + noise

# --- Computing discrete approximations for a0, A, and B -----
# using sums instead of an integral for discrete approximation
a0_data = (1 / L_data) * np.sum(f_data * dx)

# printing to sanity check
# print("a0_data =", a0_data)

A_data = []
B_data = []

for n in range(1, N_data +1):
    omega_n = 1/L_data * (2 * pi * n)
    
    An = (2 / L_data) * np.sum(f_data * np.sin(omega_n * x_data) * dx)
    Bn = (2 / L_data) * np.sum(f_data * np.cos(omega_n * x_data) * dx)
    
    A_data.append(An)
    B_data.append(Bn)
    

print("a0_data =", a0_data)
print("A_data =", A_data)
print("B_data =", B_data)

# --- Reconstructing the discrete data signal ------
fN_data = np.full_like(x_data, a0_data)

for n in range(1, N_data + 1):
    omega_n =  1/L_data * (2 * pi * n)
    fN_data += A_data[n-1] * np.sin(omega_n * x_data)
    fN_data += B_data[n-1] * np.cos(omega_n * x_data)
    
    
# --- Plotting noisy data & reconstructed Fourier approximation --- 
plt.figure()
plt.title("Fourier approximation of discrete noisy data")
plt.plot(x_data, f_data, label="Original noisy data")
plt.plot(x_data, fN_data, label="Reconstructed Fourier approximation")
plt.legend()
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.show()




# -----------------------------------------------------------------------
# -- Optional part: Convergence of Fourier approximation as N increases --
# ------------------------------------------------------------------------

# using a test function here that can't be as easily expressed as sum of sin/cos so convergence is clearer to see
def f_conv(x):
    return x**2

y_conv = f_conv(x)

# creating list of different numbers of modes to compare
N_values = [2, 5, 20]

plt.figure()
plt.title("Convergence of Fourier approximation for f(x) = x^2")
plt.plot(x, y_conv, label="Original function x^2", linewidth=2)

# computing and plotting reconstruction for each N
for N in N_values:
    a0_conv = (1 / L) * integral(y_conv, x)

    A_conv = []
    B_conv = []

    for n in range(1, N + 1):
        omega_n = (2 * pi * n) / L

        An_conv = (2 / L) * integral(y_conv * np.sin(omega_n * x), x)
        Bn_conv = (2 / L) * integral(y_conv * np.cos(omega_n * x), x)

        A_conv.append(An_conv)
        B_conv.append(Bn_conv)

    # reconstruct the function from the computed Fourier coefficients
    fN_conv = np.full_like(x, a0_conv)

    for n in range(1, N + 1):
        omega_n = (2 * pi * n) / L
        fN_conv += A_conv[n-1] * np.sin(omega_n * x)
        fN_conv += B_conv[n-1] * np.cos(omega_n * x)

    plt.plot(x, fN_conv, label=f"N = {N}")

plt.legend()
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.show()