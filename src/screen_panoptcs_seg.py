#!/usr/bin/env python3

import rospy
import numpy as np
import cv2
from mss import mss
from PIL import Image

from detector2 import Detector2

# from detectron2.utils.logger import setup_logger
# setup_logger()

# from detectron2 import model_zoo
# from detectron2.engine import DefaultPredictor
# from detectron2.config import get_cfg
# from detectron2.utils.visualizer import Visualizer
# from detectron2.data import MetadataCatalog, DatasetCatalog

class ScreenSeg(Detector2):
    
    mon = None
    rate = None

    def __init__(self):
        super().__init__()
        rospy.init_node('ScreenSeg')
        self.mon = {'left': 630, 'top': 224, 'width': 718, 'height': 722}
        self.rate = rospy.Rate(10) # 10hz
    
    def live_screen(self):
        while not rospy.is_shutdown():
            with mss() as sct:
                screenShot = sct.grab(self.mon)
                im = Image.frombytes('RGB',
                    (screenShot.width, screenShot.height), screenShot.rgb,
                )
                im = np.array(im)
            # cv2.imshow('Test', im)
            # cv2.waitKey(3)
            outputs, out = self.segment_image(im)
            cv2.imshow('Result', out.get_image()[:, :, ::-1])
            cv2.waitKey(3)
            self.rate.sleep()
        

if __name__ == '__main__':
    instance = ScreenSeg()
    instance.live_screen()



