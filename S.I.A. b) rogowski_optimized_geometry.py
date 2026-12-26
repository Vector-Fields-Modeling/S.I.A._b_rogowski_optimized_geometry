import matplotlib 
matplotlib.use('TkAgg') # Forces the correct external interactive window 
import numpy as np 
import matplotlib.pyplot as plt 
from mpl_toolkits.mplot3d import Axes3D 

# ===================================================================== 
# 1. EXPERIMENT PARAMETERS (ROGOWSKI PROFILE) 
# ===================================================================== 
s = 0.5 # Design separation distance between plates (meters) 
V_electrode = 50000 
eps0 = 8.854e-12 

# ===================================================================== 
# 2. GENERATION OF THE ROGOWSKI GEOMETRY IN 3D (REVOLUTION) 
# ===================================================================== 
num_phi = 100 
num_theta = 60 

# The phi parameter controls the advance along the streamline. 
# To model the electrode edge curving outward, phi goes from a central to a positive value. 
phi_vals = np.linspace(-1.5, 2.0, num_phi) 
theta_vals = np.linspace(0, 2 * np.pi, num_theta) 

X = np.zeros((num_phi, num_theta)) 
Y = np.zeros((num_phi, num_theta)) 
Z = np.zeros((num_phi, num_theta)) 

# Displacement and scale to center the profile in the simulation space 
x_profile = (s / np.pi) * (phi_vals + np.exp(phi_vals)) 
r_profile = (s / np.pi) * (np.pi / 2 + np.exp(phi_vals)) 

# We adjust the origin so that the central plane of the electrode starts visually coordinated 
x_min = x_profile[0] 
x_profile_adjusted = x_profile - x_min 

for i in range(num_phi): 
    X[i, :] = x_profile_adjusted[i] 
    Y[i, :] = r_profile[i] * np.cos(theta_vals) 
    Z[i, :] = r_profile[i] * np.sin(theta_vals) 

# ===================================================================== 
# 3. CALCULATION OF THE COMPARATIVE SPHERE AT THE BREAKDOWN EDGE 
# ===================================================================== 
# We take the minimum radius of curvature of the Rogowski profile for the tangent sphere 
sphere_radius = s / np.pi 
sphere_center_x = x_profile_adjusted[0] + sphere_radius 
sphere_center_y = 0.0 
sphere_angles = np.linspace(0, 2 * np.pi, 200) 
sphere_x = sphere_center_x + sphere_radius * np.cos(sphere_angles) 
sphere_y = sphere_center_y + sphere_radius * np.sin(sphere_angles) 

# ===================================================================== 
# 4. ELECTRIC FIELD OBSERVATION GRID IN THE X-Y PLANE (Z = 0) 
# ===================================================================== 
grid_x, grid_y = np.meshgrid(np.linspace(-0.2, 1.5, 45), np.linspace(-1.5, 1.5, 45)) 
Ex = np.zeros_like(grid_x) 
Ey = np.zeros_like(grid_y) 
xq_f = X.flatten() 
yq_f = Y.flatten() 
zq_f = Z.flatten() 

# Numerical simulation by superposition of equivalent surface charge 
for xq, yq, zq in zip(xq_f, yq_f, zq_f): 
    rx = grid_x - xq 
    ry = grid_y - yq 
    rz = 0.0 - zq 
    r_mag3 = (rx**2 + ry**2 + rz**2 + 1e-3)**(1.5) 
 
    Ex += rx / r_mag3 
    Ey += ry / r_mag3 

E_magnitude = np.sqrt(Ex**2 + Ey**2) 

# ===================================================================== 
# 5. FINAL LAYOUT GRAPHICAL RENDERING 
# ===================================================================== 
plt.rcParams['savefig.dpi'] = 300
fig = plt.figure(figsize=(15, 7.5), dpi=100) 
fig.suptitle("Electric Field Simulation in Vacuum: Rogowski Profile Electrode", 
             fontsize=14, fontweight='bold', y=0.96) 

# --- SUBPLOT 1: 3D Surface of Revolution --- 
ax1 = fig.add_subplot(121, projection='3d') 
surface = ax1.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none', alpha=0.85, antialiased=True) 
ax1.set_title("Analytical Electrode Geometry (Revolution)", fontsize=11, fontweight='semibold', pad=10) 
ax1.set_xlabel("X-Axis (Longitudinal Advance)") 
ax1.set_ylabel("Y-Axis (Transverse Radius)") 
ax1.set_zlabel("Z-Axis (Depth)") 

limits_x = [-0.2, 1.5] 
limits_yz = [-1.5, 1.5] 
ax1.set_xlim(limits_x) 
ax1.set_ylim(limits_yz) 
ax1.set_zlim(limits_yz) 
ax1.set_box_aspect((1, 1, 1)) 
ax1.view_init(elev=20, azim=-60) 

# --- SUBPLOT 2: Gradient and Uniformity Analysis --- 
ax2 = fig.add_subplot(122) 
contour = ax2.contourf(grid_x, grid_y, np.log1p(E_magnitude), cmap='jet', levels=100) 
ax2.quiver(grid_x, grid_y, Ex/E_magnitude, Ey/E_magnitude, color='white', alpha=0.2, scale=30) 

# Left-plane profile and pure Rogowski curve (Solid black) 
ax2.plot(x_profile_adjusted, r_profile, 'k-', linewidth=2.5, label='Pure Rogowski Profile') 
ax2.plot(x_profile_adjusted, -r_profile, 'k-', linewidth=2.5) 

# Geometric comparison sphere to notice edge relaxation 
ax2.plot(sphere_x, sphere_y, 'k--', linewidth=1.5, label='Equivalent curvature sphere') 

# ----------------------------------------------------------------- 
# DIMENSIONS ASSOCIATED WITH THE CONFORMAL TRANSFORMATION 
# ----------------------------------------------------------------- 
# Boundary bounding the asymptote of the central flat plate (s/2) 
asymptote_y = s / 2 
ax2.axhline(y=asymptote_y, color='red', linestyle=':', alpha=0.6) 
ax2.axhline(y=-asymptote_y, color='red', linestyle=':', alpha=0.6) 
ax2.text(0.18, asymptote_y + 0.01, 'Central Plane s/2', color='red', fontsize=11, fontweight='semibold') 

# Outer opening dimension at infinity of the edge 
y_max_val = r_profile[-1] 
ax2.annotate('', xy=(x_profile_adjusted[-1], -y_max_val), xytext=(x_profile_adjusted[-1], y_max_val), 
             arrowprops=dict(arrowstyle='<->', color='black', linewidth=1.2)) 
ax2.text(x_profile_adjusted[-1] - 0.29, 0, 'Edge Dispersion', 
         verticalalignment='center', rotation=90, fontsize=11, fontweight='bold') 
# ----------------------------------------------------------------- 

ax2.set_title("Electric Field Distribution and Edge Divergence", fontsize=11, fontweight='semibold', pad=10) 
ax2.set_xlabel("X-Axis (Length)", fontsize=11) 
ax2.set_ylabel("Y-Axis (Height)", rotation=270, fontsize=11, labelpad=20) 
ax2.set_xlim(-0.2, 1.5) 
ax2.set_ylim(-1.5, 1.5) 
ax2.tick_params(axis='both', labelsize=10) 
ax2.set_aspect('equal', adjustable='box') 
ax2.autoscale(False) 
ax2.grid(True, linestyle='--', alpha=0.5) 
ax2.legend(loc="upper right") 

cbar = fig.colorbar(contour, ax=ax2, orientation='vertical') 
cbar.set_label('Electric Field Intensity ln(E)', rotation=270, labelpad=15, fontsize=11) 
cbar.ax.tick_params(labelsize=10) 

plt.subplots_adjust(left=0.02, bottom=0.12, right=0.96, top=0.88, wspace=0.15, hspace=0.2)
plt.get_current_fig_manager().window.wm_geometry("+15+5")  
plt.show() 
