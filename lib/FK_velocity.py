import numpy as np
from lib.calcJacobian import calcJacobian


def FK_velocity(q_in, dq):
    """
    :param q_in: 1 x 7 vector corresponding to the robot's current configuration.
    :param dq: 1 x 7 vector corresponding to the joint velocities.
    :return:
    velocity - 6 x 1 vector corresponding to the end effector velocities.
    """

    # Jacobian (6x7)
    J = calcJacobian(q_in)

    # reshape dq (7x1)
    dq = dq.reshape((7, 1))

    # forward velocity kinematics
    velocity = J @ dq   # (6x1)

    # delete floating errors
    velocity[np.abs(velocity) < 1e-10] = 0

    return velocity
