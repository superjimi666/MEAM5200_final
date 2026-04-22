import numpy as np
from lib.calculateFK import FK


def calcJacobian(q_in):
    """
    Calculate the full Jacobian of the end effector in a given configuration
    """

    J = np.zeros((6, 7))

    fk = FK()
    A = fk.compute_Ai(q_in)

    # make T_list
    T = np.eye(4)
    T_list = [T]

    for i in range(len(A)):
        T = T @ A[i]
        T_list.append(T)

    # End effector position
    O_n = T_list[8][0:3, 3]
    #print("ee position:", O_n)

    # Jacobian
    # joint i use frame i+1 (world frame is frame 0)
    for i in range(7):
        T_i = T_list[i + 1]

        Z_i = T_i[0:3, 2]
        O_i = T_i[0:3, 3]

        Jv = np.cross(Z_i, O_n - O_i)
        Jw = Z_i

        J[0:3, i] = Jv
        J[3:6, i] = Jw

    # delete floating errors
    J[np.abs(J) < 1e-10] = 0

    return J


if __name__ == "__main__":
    q = np.array([0, 0, 0, -np.pi / 2, 0, np.pi / 2, np.pi / 4])
    print(np.round(calcJacobian(q), 3))
