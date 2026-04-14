"""
COMPOSITE WING STRUCTURAL ANALYSIS — PDR++
Aircraft : 2-seat LSA composite trainer (independent design)
Units    : SI  (N, m, Pa, kg)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

# numpy >= 2.0 renamed trapz -> trapezoid
trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz

# ─────────────────────────────────────────────────────────────────────────────
# 1. AIRCRAFT DEFINITION
# ─────────────────────────────────────────────────────────────────────────────
MTOW_kg  = 472.0          # kg
g        = 9.81           # m/s^2
W        = MTOW_kg * g    # N  -> 4630.3 N

b        = 10.30          # m  full wingspan
S        = 11.20          # m^2 planform area
AR       = b**2 / S       # 9.47
c_bar    = S / b          # 1.0874 m  (MAC, constant chord)
semi_b   = b / 2.0        # 5.15 m

t_ratio  = 0.15
t_max    = t_ratio * c_bar
h_box    = 0.55 * t_max   # wing-box depth (m)

n_lim    = 4.4
n_lim_n  = -1.76
n_ult    = 1.5 * n_lim    # 6.6

print("=" * 62)
print("  AIRCRAFT PARAMETERS")
print("=" * 62)
print(f"  MTOW        : {MTOW_kg:.1f} kg  ({W:.1f} N)")
print(f"  b / S / AR  : {b} m / {S} m^2 / {AR:.2f}")
print(f"  MAC (c_bar) : {c_bar:.4f} m")
print(f"  Wing-box h  : {h_box:.4f} m")
print(f"  Airfoil     : NACA 4415  t/c={t_ratio}")
print(f"  n_lim (+/-) : {n_lim} / {n_lim_n}")
print(f"  n_ult       : {n_ult:.1f}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. SPANWISE LOAD DISTRIBUTION  (Schrenk)
# ─────────────────────────────────────────────────────────────────────────────
N = 1000
y = np.linspace(0.0, semi_b, N)

L_total = n_lim * W
L_half  = L_total / 2.0

# Elliptic component: (4/pi/b)*sqrt(1-(2y/b)^2)
# integral over [0, semi_b] = 1/2
w_e_unit = (4.0 / (np.pi * b)) * np.sqrt(1.0 - (2.0 * y / b)**2 + 1e-14)

# Trapezoidal (rectangular chord) = uniform
# integral over [0, semi_b] = 1
w_t_unit = np.ones(N) / semi_b

# Schrenk: average
w_norm = 0.5 * (w_e_unit + w_t_unit)

# Scale so integral exactly equals L_half
scale  = L_half / trapz(w_norm, y)
w_y    = w_norm * scale

integral_w = trapz(w_y, y)
rel_err    = abs(integral_w - L_half) / L_half
print(f"\n  LOAD CHECK: integral_w = {integral_w:.2f} N  (target {L_half:.2f} N)"
      f"  rel_err={rel_err:.2e}")
assert rel_err < 1e-6, f"Load integration error: {rel_err}"

# ─────────────────────────────────────────────────────────────────────────────
# 3. SHEAR FORCE & BENDING MOMENT
# ─────────────────────────────────────────────────────────────────────────────
V_y = np.zeros(N)
M_y = np.zeros(N)

for i in range(N - 1, -1, -1):
    V_y[i] = trapz(w_y[i:], y[i:])

for i in range(N - 1, -1, -1):
    M_y[i] = trapz(V_y[i:], y[i:])

V_root = V_y[0]
M_root = M_y[0]

print(f"  Root shear   V(0)   = {V_root:.1f} N")
print(f"  Root moment  M(0)   = {M_root:.1f} Nm")
print(f"  Tip shear    V(b/2) = {V_y[-1]:.3e} N  (approx 0)")
print(f"  Tip moment   M(b/2) = {M_y[-1]:.3e} Nm (approx 0)")

# ─────────────────────────────────────────────────────────────────────────────
# 4. TORSION (integrated, NOT T = L*e directly)
# ─────────────────────────────────────────────────────────────────────────────
e_frac = 0.40 - 0.25   # shear centre at 40%c, AC at 25%c
e_c    = e_frac * c_bar

T_y = np.zeros(N)
for i in range(N - 1, -1, -1):
    T_y[i] = trapz(w_y[i:] * e_c, y[i:])

T_root = T_y[0]
print(f"  Root torsion T(0)   = {T_root:.1f} Nm")

# ─────────────────────────────────────────────────────────────────────────────
# 5. COMPOSITE MATERIAL: T300/5208 CFRP
# ─────────────────────────────────────────────────────────────────────────────
E1   = 181.0e9
E2   = 10.30e9
G12  = 7.17e9
nu12 = 0.28
nu21 = nu12 * E2 / E1

F1t  = 1500e6
F1c  = 1200e6
F2t  = 40e6
F2c  = 246e6
F6   = 68e6

t_ply    = 0.000125
rho_cfrp = 1600.0

# ─────────────────────────────────────────────────────────────────────────────
# 6. CLT FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def Q_reduced():
    d = 1.0 - nu12 * nu21
    return np.array([[E1/d,       nu12*E2/d, 0.0  ],
                     [nu12*E2/d,  E2/d,      0.0  ],
                     [0.0,        0.0,       G12  ]])

def T_mat(theta_deg):
    t  = np.radians(theta_deg)
    c2 = np.cos(t)**2
    s2 = np.sin(t)**2
    cs = np.cos(t) * np.sin(t)
    return np.array([[ c2,    s2,    2*cs ],
                     [ s2,    c2,   -2*cs ],
                     [-cs,    cs,  c2-s2  ]])

def Qbar(theta_deg):
    Q    = Q_reduced()
    Tv   = T_mat(theta_deg)
    R    = np.diag([1.0, 1.0, 2.0])
    Rinv = np.diag([1.0, 1.0, 0.5])
    return np.linalg.inv(Tv) @ Q @ Rinv @ Tv @ R

def ABD_lam(plies):
    n   = len(plies)
    A   = np.zeros((3, 3))
    B   = np.zeros((3, 3))
    D   = np.zeros((3, 3))
    for k, theta in enumerate(plies):
        Qb   = Qbar(theta)
        z_k  = (-n / 2 + k) * t_ply
        z_k1 = z_k + t_ply
        A   += Qb * (z_k1 - z_k)
        B   += Qb * (z_k1**2 - z_k**2) / 2.0
        D   += Qb * (z_k1**3 - z_k**3) / 3.0
    return A, B, D, n * t_ply

# Spar cap: [0/45/-45/0 | 0/-45/45/0]  => symmetric 8-ply
cap_plies  = [0, 45, -45, 0, 0, -45, 45, 0]
A_cap, B_cap, D_cap, t_cap_lam = ABD_lam(cap_plies)
a_cap     = np.linalg.inv(A_cap)
E_cap_eff = 1.0 / (a_cap[0, 0] * t_cap_lam)

# Skin: [45/-45/0/90 | 90/0/-45/45]  => symmetric 8-ply
skin_plies = [45, -45, 0, 90, 90, 0, -45, 45]
A_skin, B_skin, D_skin, t_skin_lam = ABD_lam(skin_plies)
A66_skin  = A_skin[2, 2]

# Web: [45/-45/0 | 0/-45/45]  => symmetric 6-ply
web_plies  = [45, -45, 0, 0, -45, 45]
A_web, B_web, D_web, t_web_lam = ABD_lam(web_plies)
A66_web   = A_web[2, 2]

print("\n" + "=" * 62)
print("  CLT RESULTS")
print("=" * 62)
print(f"  Cap layup   : {cap_plies}  t={t_cap_lam*1e3:.3f} mm")
print(f"  B_cap max   : {np.max(np.abs(B_cap)):.2e}  (must be ~0 for symmetric)")
print(f"  E_cap_eff   : {E_cap_eff/1e9:.2f} GPa")
print(f"  Skin layup  : {skin_plies}  t={t_skin_lam*1e3:.3f} mm")
print(f"  B_skin max  : {np.max(np.abs(B_skin)):.2e}")
print(f"  Web layup   : {web_plies}   t={t_web_lam*1e3:.3f} mm")
print(f"  A66_web     : {A66_web/1e6:.4f} MN/m")
print(f"  A66_skin    : {A66_skin/1e6:.4f} MN/m")

# ─────────────────────────────────────────────────────────────────────────────
# 7. WING BOX GEOMETRY
# ─────────────────────────────────────────────────────────────────────────────
c_box = 0.50 * c_bar
h     = h_box
b_cap = c_box
A_m   = c_box * h

print(f"\n  Box chord c_box : {c_box:.4f} m  (50% MAC)")
print(f"  Box height h    : {h:.4f} m  (55% t_max)")
print(f"  Enclosed area   : {A_m:.6f} m^2")

# ─────────────────────────────────────────────────────────────────────────────
# 8. SPAR CAP SIZING
# ─────────────────────────────────────────────────────────────────────────────
M_ult  = n_ult / n_lim * M_root
F_allow = F1c

A_cap_req  = M_ult / (F_allow * h)
n_ply_req  = A_cap_req / (b_cap * t_ply)
n_ply_cap  = int(np.ceil(n_ply_req))
if n_ply_cap % 2 != 0:
    n_ply_cap += 1
n_ply_cap  = max(n_ply_cap, len(cap_plies))

A_cap_act   = n_ply_cap * b_cap * t_ply
sigma_cap   = M_ult / (A_cap_act * h)
MS_cap_comp = F1c / sigma_cap - 1.0

print("\n" + "=" * 62)
print("  SPAR CAP SIZING")
print("=" * 62)
print(f"  M_ult_root  : {M_ult:.1f} Nm")
print(f"  F_allow     : {F_allow/1e6:.1f} MPa (= F1c)")
print(f"  A_cap_req   : {A_cap_req*1e6:.3f} mm^2")
print(f"  n_ply_req   : {n_ply_req:.2f}  -> {n_ply_cap} plies chosen")
print(f"  A_cap_act   : {A_cap_act*1e6:.3f} mm^2")
print(f"  sigma_cap   : {sigma_cap/1e6:.2f} MPa")
print(f"  MS_cap(comp): {MS_cap_comp:.4f}  {'OK' if MS_cap_comp>0 else 'FAIL'}")

# ─────────────────────────────────────────────────────────────────────────────
# 9. BENDING STIFFNESS EI
# ─────────────────────────────────────────────────────────────────────────────
I_caps  = 2.0 * A_cap_act * (h / 2.0)**2
I_skins = 2.0 * (b_cap * t_skin_lam) * (h / 2.0)**2
I_webs  = 2.0 * (t_web_lam * h**3 / 12.0)
I_total = I_caps + I_skins + I_webs
EI_root = E_cap_eff * I_total

print("\n" + "=" * 62)
print("  BENDING STIFFNESS")
print("=" * 62)
print(f"  I_caps   : {I_caps*1e8:.5f} e-8 m^4")
print(f"  I_skins  : {I_skins*1e8:.5f} e-8 m^4")
print(f"  I_webs   : {I_webs*1e8:.5f} e-8 m^4")
print(f"  I_total  : {I_total*1e8:.5f} e-8 m^4")
print(f"  EI_root  : {EI_root/1e6:.4f} MN.m^2")

EI_min = 0.05 * EI_root
EI_y   = EI_root * (M_y / M_root) + EI_min

# ─────────────────────────────────────────────────────────────────────────────
# 10. TORSIONAL STIFFNESS GJ (Bredt-Batho)
# ─────────────────────────────────────────────────────────────────────────────
contour = 2.0 * c_box / A66_skin + 2.0 * h / A66_web
GJ_root = 4.0 * A_m**2 / contour

print("\n" + "=" * 62)
print("  TORSIONAL STIFFNESS")
print("=" * 62)
print(f"  Contour integral : {contour:.6e} m^2/N")
print(f"  GJ_root          : {GJ_root/1e3:.3f} kN.m^2")

# ─────────────────────────────────────────────────────────────────────────────
# 11. TIP DEFLECTION
# ─────────────────────────────────────────────────────────────────────────────
theta_y = np.zeros(N)
delta_y = np.zeros(N)

integrand_EI = M_y / EI_y
for i in range(1, N):
    theta_y[i] = trapz(integrand_EI[:i+1], y[:i+1])

for i in range(1, N):
    delta_y[i] = trapz(theta_y[:i+1], y[:i+1])

delta_tip = delta_y[-1]
delta_lim = 0.40

print("\n" + "=" * 62)
print("  DEFLECTION")
print("=" * 62)
print(f"  delta_tip (limit load) : {delta_tip:.4f} m")
print(f"  Limit                  : {delta_lim:.2f} m")
print(f"  Check                  : {'PASS' if delta_tip <= delta_lim else 'FAIL'}")

# ─────────────────────────────────────────────────────────────────────────────
# 12. FAILURE ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("  FAILURE ANALYSIS")
print("=" * 62)

# 12a Fiber
MS_fib_t = F1t / sigma_cap - 1.0
MS_fib_c = F1c / sigma_cap - 1.0

# 12b Matrix
q_torsion = T_root / (2.0 * A_m)
tau_skin  = q_torsion / t_skin_lam
sigma2_m  = tau_skin   # worst-case in +-45 ply under torsion
MS_matrix = F2t / sigma2_m - 1.0

# 12c Shear failure web
q_web   = V_root / (2.0 * h)
tau_web = q_web / t_web_lam
MS_shear = F6 / tau_web - 1.0

# 12d Skin buckling
b_rib   = 0.25
a_pan   = b_rib
b_pan   = c_box
lam_pan = b_pan / a_pan
D11s = D_skin[0, 0]; D22s = D_skin[1, 1]
D12s = D_skin[0, 1]; D66s = D_skin[2, 2]
N_cr_skin  = (np.pi**2 / b_pan**2) * (D11s/lam_pan**2 + 2*(D12s+2*D66s) + D22s*lam_pan**2)
sigma_skin = M_ult * (h / 2.0) / I_total
N_skin_app = sigma_skin * t_skin_lam
MS_skin_bk = N_cr_skin / N_skin_app - 1.0

# 12e Web shear buckling
a_web = b_rib; b_web = h
ratio = a_web / b_web if a_web >= b_web else b_web / a_web
k_s   = 5.35 + 4.0 / ratio**2
D11w  = D_web[0, 0]; D22w = D_web[1, 1]
N_cr_web  = k_s * np.pi**2 / h**2 * np.sqrt(D11w * D22w)
MS_web_bk = N_cr_web / q_web - 1.0

# 12f Tsai-Wu
F11  = 1.0 / (F1t * F1c)
F22  = 1.0 / (F2t * F2c)
F66  = 1.0 / F6**2
FTW1 = 1.0/F1t - 1.0/F1c
FTW2 = 1.0/F2t - 1.0/F2c
F12  = -0.5 * np.sqrt(F11 * F22)
s1   = sigma_cap
s2   = -nu21 * E2 * (s1 / E_cap_eff)
TW_i = FTW1*s1 + FTW2*s2 + F11*s1**2 + F22*s2**2 + 2*F12*s1*s2
MS_TW = (1.0/TW_i - 1.0) if TW_i > 0 else 999.0

print(f"  sigma_cap (ult)    : {sigma_cap/1e6:.2f} MPa")
print(f"  MS fiber (tens)    : {MS_fib_t:.4f}  {'OK' if MS_fib_t>0 else 'FAIL'}")
print(f"  MS fiber (comp)    : {MS_fib_c:.4f}  {'OK' if MS_fib_c>0 else 'FAIL'}")
print(f"  tau_skin (torsion) : {tau_skin/1e6:.3f} MPa")
print(f"  MS matrix          : {MS_matrix:.4f}  {'OK' if MS_matrix>0 else 'FAIL'}")
print(f"  tau_web            : {tau_web/1e6:.3f} MPa")
print(f"  MS shear           : {MS_shear:.4f}  {'OK' if MS_shear>0 else 'FAIL'}")
print(f"  N_cr_skin          : {N_cr_skin/1e3:.3f} kN/m")
print(f"  N_skin_applied     : {N_skin_app/1e3:.4f} kN/m")
print(f"  MS skin buckle     : {MS_skin_bk:.4f}  {'OK' if MS_skin_bk>0 else 'FAIL'}")
print(f"  N_cr_web shear     : {N_cr_web/1e3:.3f} kN/m")
print(f"  N_web_applied (q)  : {q_web/1e3:.4f} kN/m")
print(f"  MS web buckle      : {MS_web_bk:.4f}  {'OK' if MS_web_bk>0 else 'FAIL'}")
print(f"  TW index           : {TW_i:.5f}  (< 1 => safe)")
print(f"  MS Tsai-Wu         : {MS_TW:.4f}  {'OK' if MS_TW>0 else 'FAIL'}")

# ─────────────────────────────────────────────────────────────────────────────
# 13. WEIGHT
# ─────────────────────────────────────────────────────────────────────────────
m_caps   = 4.0 * semi_b * A_cap_act * rho_cfrp
m_webs   = 2.0 * h * semi_b * t_web_lam * rho_cfrp
m_skins  = 2.0 * c_box * semi_b * t_skin_lam * rho_cfrp
n_ribs   = int(np.floor(semi_b / b_rib)) + 1
m_ribs   = n_ribs * (c_box * h) * t_web_lam * rho_cfrp
m_struct = m_caps + m_webs + m_skins + m_ribs

print("\n" + "=" * 62)
print("  WEIGHT ESTIMATE  (one wing semi-span)")
print("=" * 62)
print(f"  Spar caps  : {m_caps:.3f} kg  (A_cap={A_cap_act*1e6:.2f} mm^2, {n_ply_cap} plies)")
print(f"  Spar webs  : {m_webs:.3f} kg  (t={t_web_lam*1e3:.3f} mm)")
print(f"  Skins      : {m_skins:.3f} kg  (t={t_skin_lam*1e3:.3f} mm)")
print(f"  Ribs       : {m_ribs:.3f} kg  ({n_ribs} ribs @ {b_rib*1e3:.0f} mm pitch)")
print(f"  TOTAL      : {m_struct:.3f} kg  ({m_struct/MTOW_kg*100:.1f}% MTOW)")

# ─────────────────────────────────────────────────────────────────────────────
# 14. MARGINS OF SAFETY SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
MS_dict = {
    "Fiber - tension"     : MS_fib_t,
    "Fiber - compression" : MS_fib_c,
    "Matrix cracking"     : MS_matrix,
    "Web shear"           : MS_shear,
    "Skin buckling"       : MS_skin_bk,
    "Web shear buckling"  : MS_web_bk,
    "Tsai-Wu"             : MS_TW,
}

print("\n" + "=" * 62)
print("  MARGINS OF SAFETY SUMMARY")
print("=" * 62)
for name, ms in MS_dict.items():
    flag = "OK" if ms > 0 else "FAIL"
    print(f"  {name:<26}: MS = {ms:+.4f}  {flag}")

crit_name = min(MS_dict, key=MS_dict.get)
print(f"\n  CRITICAL: '{crit_name}'  MS = {MS_dict[crit_name]:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 15. PLOTS
# ─────────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 10))
fig.patch.set_facecolor('#0d1117')
gs  = GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.34)

BG   = '#161b22'
GRID = '#30363d'
TC   = '#e6edf3'

panels = [
    (0, 0, y, w_y/1e3,      'Spanwise Load w(y)',  'kN/m', '#58a6ff'),
    (0, 1, y, V_y/1e3,      'Shear Force V(y)',     'kN',   '#3fb950'),
    (1, 0, y, M_y/1e3,      'Bending Moment M(y)', 'kN.m', '#d29922'),
    (1, 1, y, delta_y*1e3,  'Tip Deflection d(y)', 'mm',   '#f78166'),
]

axes_stored = []
for (ri, ci, xd, yd, ttl, ylab, col) in panels:
    ax = fig.add_subplot(gs[ri, ci])
    ax.set_facecolor(BG)
    ax.fill_between(xd, yd, alpha=0.20, color=col)
    ax.plot(xd, yd, color=col, lw=2.2)
    ax.set_title(ttl, color=TC, fontsize=11, fontweight='bold', pad=7)
    ax.set_xlabel('y [m]', color='#8b949e', fontsize=9)
    ax.set_ylabel(ylab, color='#8b949e', fontsize=9)
    ax.tick_params(colors='#8b949e', labelsize=8)
    ax.grid(True, color=GRID, linestyle='--', lw=0.7, alpha=0.8)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID)
    ax.axhline(0, color='#484f58', lw=0.8)
    axes_stored.append(ax)

axes_stored[3].axhline(delta_lim * 1e3, color='#ff7b72', lw=1.5,
                        linestyle='--', label=f'Limit {delta_lim*1e3:.0f} mm')
axes_stored[3].legend(fontsize=8, facecolor=BG, labelcolor=TC, framealpha=0.8)

fig.suptitle(
    f"Composite Wing Analysis - PDR++  |  LSA Trainer  |  T300/5208 CFRP\n"
    f"b={b} m   W={W:.0f} N   AR={AR:.2f}   n_lim={n_lim}   n_ult={n_ult:.1f}",
    color=TC, fontsize=12, fontweight='bold', y=0.99
)

out_plot = 'wing_analysis_plots.png'
plt.savefig(out_plot, dpi=160, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f"\n  Plots saved -> {out_plot}")

# ─────────────────────────────────────────────────────────────────────────────
# FINAL SELF-CHECK
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("  FINAL SELF-CHECK")
print("=" * 62)
checks = {
    "integral_w = L_half"       : abs(trapz(w_y,y) - L_half)/L_half < 1e-6,
    "V(0) approx L_half (1%)"   : abs(V_root - L_half)/L_half < 0.01,
    "M(semi_b) approx 0"        : abs(M_y[-1]) < 0.001 * M_root,
    "V(semi_b) approx 0"        : abs(V_y[-1]) < 0.001 * V_root,
    "B_cap approx 0"            : np.max(np.abs(B_cap)) < 1e-6,
    "B_skin approx 0"           : np.max(np.abs(B_skin)) < 1e-6,
    "EI_root > 0"               : EI_root > 0,
    "GJ_root > 0"               : GJ_root > 0,
    "delta_tip finite & > 0"    : np.isfinite(delta_tip) and delta_tip > 0,
    "All MS finite"             : all(np.isfinite(v) for v in MS_dict.values()),
    "sigma_cap > 0"             : sigma_cap > 0,
    "Torsion via integration"   : T_root > 0,
}
ok = True
for desc, val in checks.items():
    status = "PASS" if val else "FAIL"
    if not val:
        ok = False
    print(f"  {desc:<36}: {status}")

print(f"\n  {'ALL SELF-CHECKS PASSED' if ok else '*** SOME CHECKS FAILED ***'}")
print("=" * 62)

# =============================================================
# SECOND-PASS REDESIGN  (fix failing modes)
# =============================================================
print("\n" + "=" * 62)
print("  SECOND-PASS REDESIGN")
print("=" * 62)

# ── Fix 1: Web shear failure
# Need tau_web = q_web / t_web_new <= F6
# t_web_new >= q_web / F6
t_web_req = q_web / F6
n_ply_web_req = t_web_req / t_ply
n_ply_web     = max(int(np.ceil(n_ply_web_req)), 2)
if n_ply_web % 2 != 0:
    n_ply_web += 1
t_web_new = n_ply_web * t_ply
tau_web_new = q_web / t_web_new
MS_shear_new = F6 / tau_web_new - 1.0
print(f"\n  Web sizing:")
print(f"    t_web_req  : {t_web_req*1e3:.3f} mm  ({n_ply_web_req:.2f} plies)")
print(f"    n_ply_web  : {n_ply_web} plies  -> t={t_web_new*1e3:.3f} mm")
print(f"    tau_web_new: {tau_web_new/1e6:.2f} MPa")
print(f"    MS shear   : {MS_shear_new:.4f}  {'OK' if MS_shear_new>0 else 'FAIL'}")

# Rebuild web D-matrix with new ply count
# Keep same proportional layup [45/-45/0]_s ratio but scale ply count
# n_ply_web must be divisible by 6 (base [45/-45/0|0/-45/45])
n_base = 6
repeats = max(1, int(np.ceil(n_ply_web / n_base)))
web_plies_new = web_plies * repeats
# Trim or pad to n_ply_web (must remain symmetric)
n_total_web = len(web_plies_new)
if n_total_web % 2 != 0:
    web_plies_new = web_plies_new[:-1]
A_web_new, _, D_web_new, t_web_lam_new = ABD_lam(web_plies_new)
A66_web_new = A_web_new[2, 2]

# Recompute web shear buckling with thicker web
k_s2   = k_s
D11w2  = D_web_new[0, 0]; D22w2 = D_web_new[1, 1]
N_cr_web2 = k_s2 * np.pi**2 / h**2 * np.sqrt(D11w2 * D22w2)
MS_web_bk_new = N_cr_web2 / q_web - 1.0
print(f"    Web buckle MS (new): {MS_web_bk_new:.4f}  {'OK' if MS_web_bk_new>0 else 'FAIL'}")

# ── Fix 2: Skin buckling — increase skin ply count
# N_cr_skin must >= N_skin_app
# N_cr proportional to D-values which scale as n^3 (for same proportion layup)
# Need: N_cr_skin_new >= N_skin_app
# Scale factor on D:  scale_D = N_skin_app / N_cr_skin  (we need this ratio >= 1)
scale_D_needed = N_skin_app / N_cr_skin   # how many times more D is needed
# D scales as t^3 for identical layup -> t_new/t_old >= scale_D^(1/3)
t_skin_scale = scale_D_needed**(1.0/3.0)
n_ply_skin_new_float = len(skin_plies) * t_skin_scale
n_ply_skin_new = max(int(np.ceil(n_ply_skin_new_float)), len(skin_plies))
if n_ply_skin_new % 2 != 0:
    n_ply_skin_new += 1

# Build new skin: replicate base layup
n_base_skin = len(skin_plies)   # 8
repeats_skin = max(1, int(np.ceil(n_ply_skin_new / n_base_skin)))
skin_plies_new = skin_plies * repeats_skin
if len(skin_plies_new) % 2 != 0:
    skin_plies_new = skin_plies_new[:-1]

A_skin_new, _, D_skin_new, t_skin_lam_new = ABD_lam(skin_plies_new)
A66_skin_new = A_skin_new[2, 2]
t_skin_new = t_skin_lam_new

# Recompute skin buckling N_cr
D11sn = D_skin_new[0, 0]; D22sn = D_skin_new[1, 1]
D12sn = D_skin_new[0, 1]; D66sn = D_skin_new[2, 2]
N_cr_skin_new = (np.pi**2 / b_pan**2) * (D11sn/lam_pan**2 + 2*(D12sn+2*D66sn) + D22sn*lam_pan**2)
MS_skin_bk_new = N_cr_skin_new / N_skin_app - 1.0

print(f"\n  Skin sizing:")
print(f"    scale_D_needed  : {scale_D_needed:.2f} x  -> t_skin scale {t_skin_scale:.2f}")
print(f"    n_ply_skin_new  : {len(skin_plies_new)} plies  -> t={t_skin_new*1e3:.3f} mm")
print(f"    N_cr_skin_new   : {N_cr_skin_new/1e3:.3f} kN/m")
print(f"    MS skin buckle  : {MS_skin_bk_new:.4f}  {'OK' if MS_skin_bk_new>0 else 'FAIL'}")

# ── Fix 3: EI (tip deflection)
# Recompute I with new skins and caps (caps unchanged)
I_skins_new = 2.0 * (b_cap * t_skin_new) * (h / 2.0)**2
I_webs_new  = 2.0 * (t_web_lam_new * h**3 / 12.0)
I_total_new = I_caps + I_skins_new + I_webs_new
EI_root_new = E_cap_eff * I_total_new

EI_min_new = 0.05 * EI_root_new
EI_y_new   = EI_root_new * (M_y / M_root) + EI_min_new

theta_new = np.zeros(N)
delta_new = np.zeros(N)
ig_new    = M_y / EI_y_new
for i in range(1, N):
    theta_new[i] = trapz(ig_new[:i+1], y[:i+1])
for i in range(1, N):
    delta_new[i] = trapz(theta_new[:i+1], y[:i+1])
delta_tip_new = delta_new[-1]

print(f"\n  Deflection (updated EI):")
print(f"    EI_root_new  : {EI_root_new/1e6:.4f} MN.m^2")
print(f"    delta_tip    : {delta_tip_new:.4f} m")
print(f"    Limit        : {delta_lim:.2f} m")
print(f"    Check        : {'PASS' if delta_tip_new<=delta_lim else 'FAIL'}")

# ── Updated GJ
contour_new = 2.0 * c_box / A66_skin_new + 2.0 * h / A66_web_new
GJ_new      = 4.0 * A_m**2 / contour_new
print(f"\n  GJ_new : {GJ_new/1e3:.3f} kN.m^2  (was {GJ_root/1e3:.3f})")

# ── Updated weight
m_caps_new   = m_caps
m_webs_new   = 2.0 * h * semi_b * t_web_lam_new * rho_cfrp
m_skins_new  = 2.0 * c_box * semi_b * t_skin_new * rho_cfrp
m_struct_new = m_caps_new + m_webs_new + m_skins_new + m_ribs

print(f"\n  Updated weight:")
print(f"    Spar caps : {m_caps_new:.3f} kg  (unchanged)")
print(f"    Spar webs : {m_webs_new:.3f} kg  ({len(web_plies_new)} plies, t={t_web_lam_new*1e3:.2f} mm)")
print(f"    Skins     : {m_skins_new:.3f} kg  ({len(skin_plies_new)} plies, t={t_skin_new*1e3:.2f} mm)")
print(f"    Ribs      : {m_ribs:.3f} kg")
print(f"    TOTAL     : {m_struct_new:.3f} kg  ({m_struct_new/MTOW_kg*100:.1f}% MTOW)")

# ── Final MS summary (redesigned)
MS_final = {
    "Fiber - tension"     : MS_fib_t,
    "Fiber - compression" : MS_fib_c,
    "Matrix cracking"     : MS_matrix,
    "Web shear"           : MS_shear_new,
    "Skin buckling"       : MS_skin_bk_new,
    "Web shear buckling"  : MS_web_bk_new,
    "Tsai-Wu"             : MS_TW,
    "Tip deflection"      : delta_lim / delta_tip_new - 1.0,
}

print("\n" + "=" * 62)
print("  FINAL REDESIGNED MARGINS OF SAFETY")
print("=" * 62)
for name, ms in MS_final.items():
    flag = "OK" if ms > 0 else "FAIL"
    print(f"  {name:<28}: MS = {ms:+.4f}  {flag}")

crit_name2 = min(MS_final, key=MS_final.get)
print(f"\n  CRITICAL: '{crit_name2}'  MS = {MS_final[crit_name2]:.4f}")
all_ok = all(v > 0 for v in MS_final.values())
print(f"\n  {'DESIGN COMPLETE - ALL MARGINS POSITIVE' if all_ok else 'REDESIGN NEEDED'}")
print("=" * 62)
