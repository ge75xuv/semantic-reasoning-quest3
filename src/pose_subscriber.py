#!/usr/bin/env python3
# roslaunch rosbridge_server rosbridge_websocket.launch

import rospy
from geometry_msgs.msg import PoseStamped
import numpy as np
from scipy.spatial.transform import Rotation as R

class PoseSubscriber():

    def __init__(self):
        rospy.init_node('pose_listener')
        self.camera_normal = np.array([[0, 0, 1]]).T # vector [0; 0; 1] since z is the forwards direction.

    def callback(self, data):
        print(f'Position: {data.pose.position}\n')
        print(f'Rotation: {data.pose.orientation}\n')
        r = R.from_quat([data.pose.orientation.x, data.pose.orientation.y, data.pose.orientation.z, data.pose.orientation.w])
        print(f'Rot Mat: {r.as_matrix()}\n')
        print(f'Direction Vector: {r.as_matrix()@self.camera_normal}\n')

        
    def subscribe_topic(self):
        rospy.Subscriber("pose_topic", PoseStamped, self.callback)
        rospy.spin()

if __name__ == '__main__':
    instance = PoseSubscriber()
    instance.subscribe_topic()