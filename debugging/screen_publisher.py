#!/usr/bin/env python3

import rospy
import Xlib.display
import numpy as np
import cv2
from mss import mss
from PIL import Image
from image_class.msg import ScreenImage

class ScreenPublisher():
    
    mon = {'left': 630, 'top': 224, 'width': 718, 'height': 722} # Got it through calculations.
    
    def live_screen(self):
        rate = rospy.Rate(10) # 10hz
        while not rospy.is_shutdown():
            with mss() as sct:
                screenShot = sct.grab(self.mon)
                img = Image.frombytes('RGB',
                    (screenShot.width, screenShot.height), screenShot.rgb,
                )
                cv2.imshow('test', np.array(img))
                cv2.waitKey(2)
            transmit = ScreenImage()
            transmit.data = np.array(img)
            # print(transmit.data.shape)
            pub.publish(transmit)
            rate.sleep()

    def window_boundaries(self):
        disp = Xlib.display.Display()
        root = disp.screen().root
        a = root.query_pointer()._data
        print(a)

if __name__ == '__main__':
    rospy.init_node('screen_cast')
    pub = rospy.Publisher('screen_publisher', ScreenImage, queue_size=10)
    instance = ScreenPublisher()
    instance.live_screen()
    # window_boundaries()