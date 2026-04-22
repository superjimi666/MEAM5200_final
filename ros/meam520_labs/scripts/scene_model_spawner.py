#!/usr/bin/env python3
"""Spawn Gazebo models from YAML: URDF dispensers and SDF cups (multiple of each)."""

import os

import rospy
from geometry_msgs.msg import Pose
from gazebo_msgs.srv import SpawnModel
from tf.transformations import quaternion_from_euler
import subprocess


def _pose_from_entry(entry, reference_frame):
    x = float(entry["x"])
    y = float(entry["y"])
    z = float(entry["z"])
    roll = float(entry.get("roll", 0.0))
    pitch = float(entry.get("pitch", 0.0))
    yaw = float(entry.get("yaw", 0.0))
    frame = str(entry.get("reference_frame", reference_frame))

    q = quaternion_from_euler(roll, pitch, yaw)
    pose = Pose()
    pose.position.x = x
    pose.position.y = y
    pose.position.z = z
    pose.orientation.x = q[0]
    pose.orientation.y = q[1]
    pose.orientation.z = q[2]
    pose.orientation.w = q[3]
    return pose, frame


def _spawn_urdf_batch(model_xml, entries, reference_frame, spawn):
    for entry in entries:
        name = entry["model_name"]
        pose, frame = _pose_from_entry(entry, reference_frame)
       
        rospy.loginfo("Spawning URDF '%s' at (%.4f, %.4f, %.4f)", name, pose.position.x, pose.position.y, pose.position.z)
        try:
            resp = spawn(
                model_name=name,
                model_xml=model_xml,
                robot_namespace="/",
                initial_pose=pose,
                reference_frame=frame,
            )
            if not resp.success:
                rospy.logerr("Spawn URDF '%s' failed: %s", name, resp.status_message)
        except rospy.ServiceException as exc:
            rospy.logerr("Spawn URDF '%s' service error: %s", name, exc)
            
            
def _load_sdf_xml(entry, default_sdf_path):
    path = entry.get("sdf_file")
    if path:
        path = os.path.expanduser(str(path))
    else:
        path = default_sdf_path
    if not path:
        return None
    if not os.path.isfile(path):
        rospy.logerr("SDF file not found: %s", path)
        return None
    with open(path, "r") as sdf_file:
        return sdf_file.read()


def _spawn_sdf_batch(entries, default_sdf_path, reference_frame, spawn):
    for entry in entries:
        name = entry["model_name"]
        xml = _load_sdf_xml(entry, default_sdf_path)
        if xml is None:
            rospy.logerr("Skipping SDF model '%s' (missing or invalid sdf path).", name)
            continue
        pose, frame = _pose_from_entry(entry, reference_frame)
        rospy.loginfo("Spawning SDF '%s' at (%.4f, %.4f, %.4f)", name, pose.position.x, pose.position.y, pose.position.z)
        try:
            resp = spawn(
                model_name=name,
                model_xml=xml,
                robot_namespace="/",
                initial_pose=pose,
                reference_frame=frame,
            )
            if not resp.success:
                rospy.logerr("Spawn SDF '%s' failed: %s", name, resp.status_message)
        except rospy.ServiceException as exc:
            rospy.logerr("Spawn SDF '%s' service error: %s", name, exc)

def _load_table_urdf_from_xacro(entry, default_xacro_path):
    path = entry.get("xacro_file")
    if path:
        path = os.path.expanduser(str(path))
    else:
        path = default_xacro_path

    if not path or not os.path.isfile(path):
        rospy.logerr("Table xacro file not found: %s", path)
        return None

    radius = float(entry.get("radius", 0.3048))
    total_height = float(entry.get("total_height", 0.02))

    cmd = [
        "rosrun", "xacro", "xacro",
        path,
        f"radius:={radius}",
        f"total_height:={total_height}",
    ]

    try:
        return subprocess.check_output(cmd).decode("utf-8")
    except subprocess.CalledProcessError as exc:
        rospy.logerr("Failed to generate table URDF from xacro: %s", exc)
        return None
def _spawn_table_batch(entries, default_xacro_path, reference_frame, spawn):
    for entry in entries:
        name = entry["model_name"]
        xml = _load_table_urdf_from_xacro(entry, default_xacro_path)
        if xml is None:
            rospy.logerr("Skipping TABLE '%s' (invalid xacro or generation failed).", name)
            continue

        pose, frame = _pose_from_entry(entry, reference_frame)

        rospy.loginfo(
            "Spawning TABLE '%s' at (%.4f, %.4f, %.4f)",
            name, pose.position.x, pose.position.y, pose.position.z
        )

        try:
            resp = spawn(
                model_name=name,
                model_xml=xml,
                robot_namespace="/turntable",
                initial_pose=pose,
                reference_frame=frame,
            )
            if not resp.success:
                rospy.logerr("Spawn TABLE '%s' failed: %s", name, resp.status_message)
        except rospy.ServiceException as exc:
            rospy.logerr("Spawn TABLE '%s' service error: %s", name, exc)

def main():
    rospy.init_node("scene_model_spawner")

    urdf_param = rospy.get_param("~urdf_param", "/dispenser_description")
    reference_frame = rospy.get_param("~reference_frame", "world")
    default_cup_sdf = rospy.get_param("~default_cup_sdf", "")

    dispensers = rospy.get_param("~dispensers", [])
    cups = rospy.get_param("~cups", [])
    tables = rospy.get_param("~tables", [])
    default_table_xacro = rospy.get_param("~default_table_xacro", "")

    if not isinstance(dispensers, list):
        rospy.logerr("~dispensers must be a list.")
        dispensers = []
    if not isinstance(cups, list):
        rospy.logerr("~cups must be a list.")
        cups = []
    if not isinstance(tables, list):
        rospy.logerr("~tables must be a list.")
        tables = []

    if len(dispensers) == 0 and len(cups) == 0 and len(tables) == 0:
        rospy.logwarn("~dispensers, ~cups, and ~tables are all empty; nothing to spawn.")
        return

    rospy.wait_for_service("/gazebo/spawn_urdf_model", timeout=120.0)
    spawn_urdf = rospy.ServiceProxy("/gazebo/spawn_urdf_model", SpawnModel)

    if len(dispensers) > 0:
        try:
            urdf_xml = rospy.get_param(urdf_param)
        except KeyError:
            rospy.logfatal("URDF XML param '%s' not found (needed for dispensers).", urdf_param)
            return
        _spawn_urdf_batch(urdf_xml, dispensers, reference_frame, spawn_urdf)

    if len(cups) > 0:
        default_sdf = str(default_cup_sdf or "").strip()
        for entry in cups:
            per = str(entry.get("sdf_file") or "").strip()
            if not per and not default_sdf:
                rospy.logfatal(
                    "Cup '%s' needs sdf_file or ~default_cup_sdf.",
                    entry.get("model_name", "?"),
                )
                return
        rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=120.0)
        spawn_sdf = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
        _spawn_sdf_batch(cups, default_cup_sdf, reference_frame, spawn_sdf)

    if len(tables) > 0:
        _spawn_table_batch(tables, default_table_xacro, reference_frame, spawn_urdf)

if __name__ == "__main__":
    main()
