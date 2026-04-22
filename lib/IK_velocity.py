import numpy as np
from lib.calcJacobian import calcJacobian


def IK_velocity(q_in, v_in, omega_in):
    """
    Inverse velocity kinematics
    """

    # Jacobian
    J = calcJacobian(q_in)   # 6x7

    # reshape
    v_in = v_in.reshape((3, 1))
    omega_in = omega_in.reshape((3, 1))

    xi = np.vstack((v_in, omega_in))   # 6x1

    # delete NaN
    valid_rows = ~np.isnan(xi).flatten()

    J_valid = J[valid_rows, :]
    xi_valid = xi[valid_rows]

    # linear solve for dq
    if J_valid.shape[0] > 0:
        dq = np.linalg.pinv(J_valid) @ xi_valid
    else:
        dq = np.zeros((7, 1))

    # output reshape
    dq = dq.reshape((1, 7))

    # delete floating errors
    dq[np.abs(dq) < 1e-10] = 0

    return dq
