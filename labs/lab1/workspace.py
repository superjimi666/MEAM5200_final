from lib.calculateFK import FK
from core.interfaces import ArmController

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

fk = FK()

# the dictionary below contains the data returned by calling arm.joint_limits()
limits = [
    {'lower': -2.8973, 'upper': 2.8973},
    {'lower': -1.7628, 'upper': 1.7628},
    {'lower': -2.8973, 'upper': 2.8973},
    {'lower': -3.0718, 'upper': -0.0698},
    {'lower': -2.8973, 'upper': 2.8973},
    {'lower': -0.0175, 'upper': 3.7525},
    {'lower': -2.8973, 'upper': 2.8973}
 ]

# TODO: create plot(s) which visualize the reachable workspace of the Panda arm,
# accounting for the joint limits.
#
# We've included some very basic plotting commands below, but you can find
# more functionality at https://matplotlib.org/stable/index.html

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")
ax.set_title("Reachable Workspace")

# TODO: update this with real results

num_samples = 20000
link_radius = 0.05  # cylinder radius (m), adjustable

xs = []
ys = []
zs = []

def segment_distance(p1, p2, q1, q2):
    """
    Compute minimum distance between two 3D line segments
    """
    u = p2 - p1
    v = q2 - q1
    w0 = p1 - q1

    a = np.dot(u, u)
    b = np.dot(u, v)
    c = np.dot(v, v)
    d = np.dot(u, w0)
    e = np.dot(v, w0)

    denom = a*c - b*b

    if denom == 0:
        sc = 0.0
        tc = d/b if b != 0 else 0.0
    else:
        sc = (b*e - c*d) / denom
        tc = (a*e - b*d) / denom

    sc = np.clip(sc, 0, 1)
    tc = np.clip(tc, 0, 1)

    closest_p = p1 + sc * u
    closest_q = q1 + tc * v

    return np.linalg.norm(closest_p - closest_q)


for _ in range(num_samples):

    q = np.array([
        np.random.uniform(limit['lower'], limit['upper'])
        for limit in limits
    ])

    jointPositions, T0e = fk.forward(q)
    pos = T0e[:3, 3]

    # ----------------------------
    # Base constraint: z > 0
    # ----------------------------
    if pos[2] <= 0:
        continue

    # ----------------------------
    # Self-collision check
    # ----------------------------

    collision = False

    # Each link is segment between joint i and i+1
    # Ignore adjacent links
    num_joints = jointPositions.shape[0]

    for i in range(num_joints - 1):
        for j in range(i + 2, num_joints - 1):

            p1 = jointPositions[i]
            p2 = jointPositions[i + 1]

            q1 = jointPositions[j]
            q2 = jointPositions[j + 1]

            dist = segment_distance(p1, p2, q1, q2)

            if dist < 2 * link_radius:
                collision = True
                break

        if collision:
            break

    if collision:
        continue

    # ----------------------------
    # If valid configuration
    # ----------------------------
    xs.append(pos[0])
    ys.append(pos[1])
    zs.append(pos[2])

xs = np.array(xs)
ys = np.array(ys)
zs = np.array(zs)


# ----------- 基本统计分析 -----------
x_max, x_min = np.max(xs), np.min(xs)
y_max, y_min = np.max(ys), np.min(ys)
z_max, z_min = np.max(zs), np.min(zs)

r = np.sqrt(xs**2 + ys**2 + zs**2)
r_max = np.max(r)

ax.scatter(xs, ys, zs, s=1, alpha=0.3)

# ----------- 在图中显示统计信息 -----------
textstr = '\n'.join((
    f'X range: [{x_min:.2f}, {x_max:.2f}] m',
    f'Y range: [{y_min:.2f}, {y_max:.2f}] m',
    f'Z range: [{z_min:.2f}, {z_max:.2f}] m',
    f'Max reach r: {r_max:.2f} m'
))

ax.text2D(0.8, 0, textstr, transform=ax.transAxes,
          fontsize=10, verticalalignment='top',
          bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.show()
