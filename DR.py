import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import sobel

# -------------------------------
# PART 1: Drug Dosage Model
# -------------------------------

def concentration(D, t, k):
    return D * np.exp(-k * t)

D = 100      # dosage
k = 0.2      # elimination rate
t = np.linspace(0, 10, 100)

C = concentration(D, t, k)

# Partial derivative w.r.t dosage
dC_dD = np.exp(-k * t)

plt.figure()
plt.plot(t, C, label="Drug Concentration")
plt.plot(t, dC_dD, label="∂C/∂D (Sensitivity)")
plt.xlabel("Time")
plt.ylabel("Value")
plt.legend()
plt.title("Drug Dosage Sensitivity")
plt.show()

print("Drug dosage model executed successfully!")


# -------------------------------
# PART 2: Medical Imaging (Gradient)
# -------------------------------

# Create a synthetic MRI image
image = np.zeros((100, 100))
image[30:70, 30:70] = 1  # square tumor region

# Compute gradients
gx = sobel(image, axis=0)
gy = sobel(image, axis=1)

gradient_magnitude = np.sqrt(gx**2 + gy**2)

plt.figure()
plt.imshow(gradient_magnitude, cmap="gray")
plt.title("Gradient Magnitude (Tumor Edges)")
plt.colorbar()
plt.show()

print("Medical imaging gradient computed successfully!")