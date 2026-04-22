import numpy as np
from math import pi, acos
from scipy.linalg import null_space
from lib.calcJacobian import calcJacobian
from lib.calculateFK import FK


class IK:
    lower = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
    upper = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
    center = lower + (upper - lower) / 2

    fk = FK()

    def __init__(self, linear_tol=1e-4, angular_tol=1e-3, max_steps=1000, min_step_size=1e-5):
        self.linear_tol = linear_tol
        self.angular_tol = angular_tol
        self.max_steps = max_steps
        self.min_step_size = min_step_size

    ######################
    ## Helper Functions ##
    ######################

    @staticmethod
    def displacement_and_axis(target, current):
        displacement = target[0:3, 3] - current[0:3, 3]

        R_t = target[0:3, 0:3]
        R_c = current[0:3, 0:3]

        R = R_t @ R_c.T

        axis = np.array([
            R[2,1] - R[1,2],
            R[0,2] - R[2,0],
            R[1,0] - R[0,1]
        ]) / 2.0

        return displacement, axis

    @staticmethod
    def distance_and_angle(G, H):
        # distance
        distance = np.linalg.norm(G[0:3, 3] - H[0:3, 3])

        # rotation difference
        R = G[0:3, 0:3] @ H[0:3, 0:3].T

        cos_angle = (np.trace(R) - 1) / 2
        cos_angle = np.clip(cos_angle, -1, 1)

        angle = acos(cos_angle)

        return distance, angle

    def is_valid_solution(self, q, target):
        # joint limits
        if np.any(q < self.lower) or np.any(q > self.upper):
            return False, "Joint limits violated"

        # FK
        _, pose = self.fk.forward(q)

        d, ang = self.distance_and_angle(target, pose)

        if d < self.linear_tol and ang < self.angular_tol:
            return True, "Solution found"

        return False, "Pose error too large"

    ####################
    ## Task Functions ##
    ####################

    @staticmethod
    def end_effector_task(q, target):
        fk = FK()
        _, current = fk.forward(q)

        # error in task space
        displacement, axis = IK.displacement_and_axis(target, current)

        v = displacement
        omega = axis

        xi = np.hstack((v, omega))

        J = calcJacobian(q)

        dq = np.linalg.pinv(J) @ xi

        return dq

    @staticmethod
    def joint_centering_task(q, rate=5e-1):
        offset = 2 * (q - IK.center) / (IK.upper - IK.lower)
        dq = rate * -offset
        return dq

    ###############################
    ## Inverse Kinematics Solver ##
    ###############################

    def inverse(self, target, seed, alpha):
        q = seed.copy()
        rollout = []

        for _ in range(self.max_steps):
            rollout.append(q.copy())

            # primary
            dq_ik = IK.end_effector_task(q, target)

            # secondary
            dq_center = IK.joint_centering_task(q)

            # ===== Task prioritization =====
            J = calcJacobian(q)
            N = null_space(J)

            if N.size > 0:
                dq = dq_ik + N @ (N.T @ dq_center)
            else:
                dq = dq_ik

            # termination check
            if np.linalg.norm(dq) < self.min_step_size:
                break

            # update
            q = q + alpha * dq

        success, message = self.is_valid_solution(q, target)
        return q, rollout, success, message


################################
## Simple Testing Environment ##
################################

if __name__ == "__main__":
    np.set_printoptions(suppress=True, precision=5)

    ik = IK()

    seed = np.array([0, 0, 0, -pi / 2, 0, pi / 2, pi / 4])

    target = np.array(
        [
            [0, -1, 0, -0.2],
            [-1, 0, 0, 0],
            [0, 0, -1, 0.5],
            [0, 0, 0, 1],
        ]
    )

    q_pseudo, rollout_pseudo, success_pseudo, message_pseudo = ik.inverse(
        target, seed, alpha=0.5
    )

    for i, q_pseudo in enumerate(rollout_pseudo):
        joints, pose = ik.fk.forward(q_pseudo)
        d, ang = IK.distance_and_angle(target, pose)
        print(
            "iteration:",
            i,
            " q =",
            q_pseudo,
            " d={d:3.4f}  ang={ang:3.3f}".format(d=d, ang=ang),
        )

    print("\n   Success: ", success_pseudo, ":  ", message_pseudo)
    print("   Solution: ", q_pseudo)
    print("   #Iterations : ", len(rollout_pseudo))
