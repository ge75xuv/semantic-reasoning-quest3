#!/usr/bin/env python3
# roslaunch rosbridge_server rosbridge_websocket.launch

import rospy
from geometry_msgs.msg import PoseStamped
from image_class.srv import Pose
import numpy as np
from scipy.spatial.transform import Rotation as R
import time

class PoseSubscriberServer():

    orientation = None
    position = None
    oculus_simulation = False
    unity_connect = False

    def __init__(self):
        rospy.init_node('pose_listener_server')

    def callback(self, data):
        self.unity_connect = True
        if self.oculus_simulation:
            self.orientation = [-data.pose.orientation.x, -data.pose.orientation.y, data.pose.orientation.z, data.pose.orientation.w]
            self.position = [data.pose.position.x, data.pose.position.y, -data.pose.position.z]
        else:
            self.orientation = [data.pose.orientation.x, data.pose.orientation.y, data.pose.orientation.z, data.pose.orientation.w]
            self.position = [data.pose.position.x, data.pose.position.y, data.pose.position.z]
        self.r = R.from_quat(self.orientation)
        print(f'Rot Mat: {self.r.as_matrix()}\n')
        self.t = np.array([self.position]).T
        print(self.t)

    def pose_response(self,req):
        if req.request and self.unity_connect:
            resp = Pose._response_class()
            resp.orientation = self.orientation
            resp.position = self.position
            return resp
    
    def subscribe_topic(self):
        rospy.Subscriber("/pose_topic", PoseStamped, self.callback)
        rospy.Service("/pose_service", Pose, self.pose_response)
        rospy.spin()

if __name__ == '__main__':
    instance = PoseSubscriberServer()
    instance.subscribe_topic()