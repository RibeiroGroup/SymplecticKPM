import numpy as np
import subprocess

for N in range(1000, 5001, 1000):
    freq_x_cm = np.sqrt(2000**2 - 600**2) / (N)
    gamma = 1
    subprocess.run([
        "python", 'generate_input.py', f"system1000_gamma{gamma}.json", 
        "--output", f"system{N}_gamma{gamma}.json",
        "--set",  f"phonon.N={N}",
        "--set", f"cavity.generation.N_cav={N/2}",
        "--set", f"cavity.generation.freq_x_cm={freq_x_cm}"
    ])