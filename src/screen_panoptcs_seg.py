#!/usr/bin/env python3

import rospy
import numpy as np
from scipy.spatial.transform import Rotation as R
import cv2
from detector2 import Detector2
from mesh_processor import MeshProcessor
from image_class.srv import Pose, Screen

class ScreenSeg(Detector2, MeshProcessor):

    def __init__(self):
        super(Detector2).__init__()
        super(MeshProcessor).__init__()
        rospy.init_node('ScreenSeg')
        self.mon = {'left': 630, 'top': 224, 'width': 718, 'height': 722}
        self.rate = rospy.Rate(10) # 10hz
        rospy.wait_for_service('/pose_service')
        # rospy.wait_for_service('/screen_service')
    
    def get_service_response(self):
        pose_client = rospy.ServiceProxy("/pose_service", Pose)
        # screen_client = rospy.ServiceProxy("/screen_service", Screen)
        pose_response = pose_client(True)
        print(pose_response)
        # screen_response = screen_client(True)
        rospy.spin()
    
    def image_callback(self, data):
        self.image = data.data

    def pose_callback(self, data):
        self.t = np.array([[data.pose.position.x, data.pose.position.y, data.pose.position.z]]).T
        self.rotation = R.from_quat([data.pose.orientation.x, data.pose.orientation.y, data.pose.orientation.z, data.pose.orientation.w])


if __name__ == '__main__':
    instance = ScreenSeg()
    instance.get_service_response()



