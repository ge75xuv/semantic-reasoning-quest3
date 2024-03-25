#!/usr/bin/env python3
# roslaunch rosbridge_server rosbridge_websocket.launch

import rospy
from geometry_msgs.msg import PoseStamped
import numpy as np
from scipy.spatial.transform import Rotation as R
import time

class PoseSubscriber():

    def __init__(self):
        rospy.init_node('pose_listener')

    def callback(self, data):
        # print(f'Position: {data.pose.position}\n')
        # print(f'Rotation: {data.pose.orientation}\n')
        self.r = R.from_quat([data.pose.orientation.x, data.pose.orientation.y, data.pose.orientation.z, data.pose.orientation.w])
        print(f'Rot Mat: {self.r.as_matrix()}\n')
        # print(f'Direction Vector: {r.as_matrix()@self.camera_normal}\n')
        self.t = np.array([[data.pose.position.x, data.pose.position.y, data.pose.position.z]]).T
        time.sleep(5)

    def subscribe_topic(self):
        rate = rospy.Rate(2)
        while not rospy.is_shutdown():
            rospy.Subscriber("pose_topic", PoseStamped, self.callback)
            rate.sleep()

if __name__ == '__main__':
    instance = PoseSubscriber()
    instance.subscribe_topic()