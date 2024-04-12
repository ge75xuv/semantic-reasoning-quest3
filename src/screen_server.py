#!/usr/bin/env python3

import threading
import rospy
import Xlib.display
import numpy as np
import cv2
from cv_bridge import CvBridge
from mss import mss

from image_class.msg import ScreenImage
from image_class.srv import Screen

class ScreenServer():
    
    monitor_number = 2 # Secondary Display

    mon = {'left': 630, 'top': 224, 'width': 718, 'height': 722} # Got it through calculations.
    mon = {'left': (1920*(monitor_number-1)) + 630, 'top': 224, 'width': 718, 'height': 722, 'mon': monitor_number}
    
    def __init__(self):
        rospy.init_node('screen_cast')
        self.bridge = CvBridge()
        live_screen_thread = threading.Thread(target=self.live_screen)
        live_screen_thread.start()
    
    def service_publisher(self):
        service = rospy.Service('/screen_service', Screen, self.screen_response)
        rospy.spin()
    
    def screen_response(self, req):
        if req.request:
            if self.img.shape[0] != 0:
                resp = Screen._response_class()
                im_message = self.bridge.cv2_to_imgmsg(self.img)
                resp.data = im_message
                return resp
    
    def live_screen(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown():
            with mss() as sct:
                self.img = np.array(sct.grab(self.mon))
                cv2.imshow('test', self.img)
                cv2.waitKey(2)
            rate.sleep()

    def window_boundaries(self):
        disp = Xlib.display.Display()
        root = disp.screen().root
        a = root.query_pointer()._data
        print(a)

if __name__ == '__main__':
    instance = ScreenServer()
    instance.service_publisher()