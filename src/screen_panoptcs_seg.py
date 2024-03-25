#!/usr/bin/env python3

import rospy
from geometry_msgs.msg import PoseStamped

import numpy as np
from scipy.spatial.transform import Rotation as R
import cv2
from mss import mss
from PIL import Image
from detector2 import Detector2

class ScreenSeg(Detector2):
    
    mon = None
    rate = None

    def __init__(self):
        super().__init__()
        rospy.init_node('ScreenSeg')
        self.mon = {'left': 630, 'top': 224, 'width': 718, 'height': 722}
        self.rate = rospy.Rate(10) # 10hz
    
    def subscribe_topic(self):
        rospy.Subscriber("pose_topic", PoseStamped, self.pose_callback)
        rospy.spin()
    
    def pose_callback(self, data):
        self.t = np.array([[data.pose.position.x, data.pose.position.y, data.pose.position.z]]).T
        self.rotation = R.from_quat([data.pose.orientation.x, data.pose.orientation.y, data.pose.orientation.z, data.pose.orientation.w])
        self.live_screen()

    def live_screen(self):
        while not rospy.is_shutdown():
            with mss() as sct:
                screenShot = sct.grab(self.mon)
                im = Image.frombytes('RGB',
                    (screenShot.width, screenShot.height), screenShot.rgb,
                )
                im = np.array(im)
            outputs, out = self.segment_image(im)
            cv2.imshow('Result', out.get_image()[:, :, ::-1])
            cv2.waitKey(3)
            self.rate.sleep()
        

if __name__ == '__main__':
    instance = ScreenSeg()
    instance.live_screen()
    # instance.subscribe_topic()



