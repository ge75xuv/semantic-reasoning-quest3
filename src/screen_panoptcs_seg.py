#!/usr/bin/env python3

import rospy
from cv_bridge import CvBridge
import numpy as np
from scipy.spatial.transform import Rotation as R
import cv2

from detector2 import Detector2
from mesh_processor import MeshProcessor
from image_class.srv import Pose, Screen

class ScreenSeg(Detector2, MeshProcessor):

    def __init__(self):
        Detector2.__init__(self)
        MeshProcessor.__init__(self)
        self.bridge = CvBridge()
        rospy.init_node('ScreenSeg')
        self.mon = {'left': 630, 'top': 224, 'width': 718, 'height': 722}
        self.rate = rospy.Rate(50) # 50hz
        rospy.wait_for_service('/pose_service')
        rospy.wait_for_service('/screen_service')
    
    def get_service_response(self):
        # Service Proxies
        pose_client = rospy.ServiceProxy("/pose_service", Pose)
        screen_client = rospy.ServiceProxy("/screen_service", Screen)
        
        # Call Services
        pose_response = pose_client(True)
        screen_response = screen_client(True)
        
        # Receive Responces
        self.position = pose_response.position
        self.orientation = pose_response.orientation
        self.orientation2rotation()
        self.image = self.bridge.imgmsg_to_cv2(screen_response.data)[:,:,:-1] # Get rid of the 4th channel

    def orientation2rotation(self):
        self.t = np.array([self.position]).T
        self.r = R.from_quat(self.orientation).as_matrix()

    def main(self):
        while not rospy.is_shutdown():
            self.get_service_response()
            outputs, out = self.segment_image(self.image)
            cv2.imshow('Result', out.get_image()[:, :, ::-1])
            cv2.waitKey(2)
            # print(outputs['instances'].pred_masks.shape) => torch.Size([8, 722, 718])
            # print(outputs['instances'].pred_masks.shape[0])
            if outputs['instances'].pred_masks.shape[0] == 0:
                continue
            else:
                pred_classes = outputs["instances"].pred_classes.tolist()
                masks = outputs['instances'].pred_masks
                masks = masks.to('cpu').numpy()
                for i, mask in enumerate(masks):
                    is_encoded, color = self.get_color(pred_classes, i)
                    if not is_encoded:
                        print(f'{pred_classes[i]} is not encoded')
                        continue
                    else:
                        smaller_mask = self.mask_gradient(mask)
                        ind_mask = self.mask2ind2(smaller_mask) # Has the shape (N,)
                        direction = (self.r@self.pixel_normals.T).T
                        world_coords_frame = (self.r@instance.start_frame_pose.T + self.t).T
                        direction = direction[ind_mask]
                        world_coords_frame = world_coords_frame[ind_mask]
                        self.ray_trace(world_coords_frame, direction, color)
            self.rate.sleep()
        self.display()


if __name__ == '__main__':
    instance = ScreenSeg()
    instance.main()



