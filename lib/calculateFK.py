import numpy as np
from math import pi


def dh(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta)*np.cos(alpha),  np.sin(theta)*np.sin(alpha), a*np.cos(theta)],
        [np.sin(theta),  np.cos(theta)*np.cos(alpha), -np.cos(theta)*np.sin(alpha), a*np.sin(theta)],
        [0,              np.sin(alpha),               np.cos(alpha),               d],
        [0,              0,                           0,                           1]
    ])


class FK():

    def __init__(self):
        pass


    def forward(self, q):
        """
        INPUT:
        q - 1x7 vector of joint angles [q1,...,q7]

        OUTPUTS:
        jointPositions - (7x3) matrix of joint positions (real joint positons)
        T0e - (4x4) end effector pose
        """

        theta1, theta2, theta3, theta4, theta5, theta6, theta7 = q

        # dh chain
        A = []
        A.append(dh(0,       0,        0.141, 0))
        A.append(dh(0,      -np.pi/2,  0.192, theta1))
        A.append(dh(0,       np.pi/2,  0,     theta2))
        A.append(dh(0.0825,  np.pi/2,  0.316, theta3))
        A.append(dh(0.0825,  np.pi/2,  0,     theta4 + pi))
        A.append(dh(0,      -np.pi/2,  0.384, theta5))
        A.append(dh(0.088,   np.pi/2,  0,     theta6 - pi))
        A.append(dh(0,       0,        0.210, theta7 - pi/4))

        # forward kinematics
        T = np.eye(4)

        joint_positions = []

        # world frame
        joint_positions.append(T[0:3, 3])

        # real joints
        for i in range(len(A)):
            T = T @ A[i]
            joint_positions.append(T[0:3, 3])

        jointPositions = np.array(joint_positions)

        # delete world frame
        jointPositions = jointPositions[1:]

        # joint3, index2, z + 0.195
        jointPositions[2, 2] += 0.195

        # joint5, index4, x + 0.0825
        jointPositions[4, 0] += 0.0825

        # joint6, index5, y + 0.015
        jointPositions[5, 1] += 0.015

        # joint7, index6, z - 0.051
        jointPositions[6, 2] -= 0.051

        # homogeneous transformation matrix
        T0e = T

        # delete floating errors
        jointPositions[np.abs(jointPositions) < 1e-10] = 0
        T0e[np.abs(T0e) < 1e-10] = 0

        return jointPositions, T0e


    def compute_Ai(self, q):
        """
        every DH transformation（used for Jacobian）
        """

        theta1, theta2, theta3, theta4, theta5, theta6, theta7 = q

        A = []
        A.append(dh(0,       0,        0.141, 0))
        A.append(dh(0,      -np.pi/2,  0.192, theta1))
        A.append(dh(0,       np.pi/2,  0,     theta2))
        A.append(dh(0.0825,  np.pi/2,  0.316, theta3))
        A.append(dh(0.0825,  np.pi/2,  0,     theta4 + pi))
        A.append(dh(0,      -np.pi/2,  0.384, theta5))
        A.append(dh(0.088,   np.pi/2,  0,     theta6 - pi))
        A.append(dh(0,       0,        0.210, theta7 - pi/4))

        for i in range(len(A)):
            A[i][np.abs(A[i]) < 1e-10] = 0
            A[i][np.abs(A[i] - 1) < 1e-10] = 1
            A[i][np.abs(A[i] + 1) < 1e-10] = -1

        return A


if __name__ == "__main__":

    fk = FK()

    q = np.array([0, 0, 0, -pi/2, 0, pi/2, pi/4])

    joint_positions, T0e = fk.forward(q)
    A= fk.compute_Ai(q)

    print("Joint Positions:\n", joint_positions)
    print("End Effector Pose:\n", T0e)
    print("A list:")
    for Ai in A:
        print(Ai)
