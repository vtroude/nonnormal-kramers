import numpy as np
import matplotlib.pyplot as plt

kappa   = 5

# Simulation parameters
D = 1.0/kappa       # Cell division rate
C = 100       # Total number of CpG dyads
dt = 0.01     # Time step
T = 50        # Total time
n_steps = int(T / dt)
time = np.linspace(0, T, n_steps)

# Hyper-parameters from Table 2
k11 = 2.1
k12 = 2e-5
k21 = 10*kappa
k22 = 1e-2
k31 = 1/kappa
k32 = 1e-2
k41 = 4
k42 = 2e-4

# Noise strength (standard deviation)
sigma = 1

# Functions for the rate terms
def A1(x1):
    return (k11 - k12 * x1**2) + (k31 + k32 * x1**2) + 0.5 * D

def A2(x1):
    return (k31 + k32 * x1**2) + 0.5 * D

def A3(x1):
    return (k31 + k32 * x1**2) + 0.5 * D

def B1(x3):
    return k21 + k22 * x3**2

def B2(x3):
    return (k21 + k22 * x3**2) + (k41 - k42 * x3**2) + D

def B3(x3):
    return k21 + k22 * x3**2

# Initialize arrays for x1, x3
x1 = np.zeros(n_steps)
x3 = np.zeros(n_steps)

# Initial conditions
x1[0] = 90   # Start at 50 unmethylated dyads
x3[0] = 5   # Start at 50 methylated dyads

# Euler-Maruyama integration
for i in range(1, n_steps):
    current_x1 = x1[i-1]
    current_x3 = x3[i-1]
    
    # Deterministic components
    dx1_det = -A1(current_x1) * current_x1 - A2(current_x1) * current_x3 + A3(current_x1) * C
    dx3_det = -B1(current_x3) * current_x1 - B2(current_x3) * current_x3 + B3(current_x3) * C
    
    # Stochastic components (Gaussian noise)
    dx1_stoch = sigma * np.sqrt(dt) * np.random.randn()
    dx3_stoch = sigma * np.sqrt(dt) * np.random.randn()
    
    # Update
    x1[i] = current_x1 + dx1_det * dt + dx1_stoch
    x3[i] = current_x3 + dx3_det * dt + dx3_stoch
    
    # Ensure x1 and x3 remain in [0, C]
    x1[i] = np.clip(x1[i], 0, C)
    x3[i] = np.clip(x3[i], 0, C)
    
    # Ensure x1 + x3 <= C
    if x1[i] + x3[i] > C:
        total = x1[i] + x3[i]
        # Re-scale proportionally to fit within C
        x1[i] *= C / total
        x3[i] *= C / total

# Calculate methylation fraction over time
methylation_fraction = x3 / C

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(time, x1, label='Unmethylated (x1)')
plt.plot(time, C - x1 - x3, label='Hemimethylated (x2)')
plt.plot(time, x3, label='Methylated (x3)')
plt.xlabel('Time')
plt.ylabel('Number of CpG Dyads')
plt.title('Simulation of Eq. (2.3) with Gaussian Noise')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(time, methylation_fraction, color='purple')
plt.xlabel('Time')
plt.ylabel('Methylation Fraction (x3 / C)')
plt.title('Evolution of Methylation Fraction with Noise')
plt.grid(True)
plt.show()
