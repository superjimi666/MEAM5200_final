#!/usr/bin/env python3
import rospy
from gazebo_msgs.srv import ApplyJointEffort, GetJointProperties

def main():
    rospy.init_node("dispenser_spring")
    rospy.wait_for_service("/gazebo/get_joint_properties")
    rospy.wait_for_service("/gazebo/apply_joint_effort")
    get_joint = rospy.ServiceProxy("/gazebo/get_joint_properties", GetJointProperties)
    apply_effort = rospy.ServiceProxy("/gazebo/apply_joint_effort", ApplyJointEffort)

    joints = ["dispenser1::lever", "dispenser2::lever"]
    k = 1.0      # spring stiffness
    b = 0.3      # damping
    dt = rospy.Duration(0, 10000000)  # 10ms
    rate = rospy.Rate(100)

    while not rospy.is_shutdown():
        for j in joints:
            try:
                props = get_joint(j)
                if props.success:
                    torque = -k * props.position[0] - b * props.rate[0]
                    apply_effort(j, torque, rospy.Time.now(), dt)
            except:
                pass
        rate.sleep()

if __name__ == "__main__":
    main()
