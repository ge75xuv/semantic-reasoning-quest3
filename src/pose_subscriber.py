#!/usr/bin/env python3
# roslaunch rosbridge_server rosbridge_websocket.launch

import rospy
from geometry_msgs.msg import PoseStamped
import numpy as np
from scipy.spatial.transform import Rotation as R
import time

class PoseSubscriber():

    image_size = (722, 718)
    fx = 429.92844527
    fy = 427.97185559
    cx = 360.74974559
    cy = 372.04248044

    def __init__(self):
        rospy.init_node('pose_listener')
        self.camera_normal = np.array([[0, 0, 1]]).T # vector [0; 0; 1] since z is the forwards direction.
        sy = np.arange(0,self.image_size[0])
        sx = np.arange(0,self.image_size[1])
        ygrid, xgrid = np.meshgrid(sy,sx)
        pix = np.reshape(ygrid, (-1,1), order='F') # REshaping into Nx1 vector, F: col major
        xgrid = np.reshape(xgrid, (-1,1), order='F')
        pix = np.concatenate((pix, xgrid), axis=1)
        self.coords = self.pix2im_coords(pix)
        print(self.coords)

    def callback(self, data):
        # print(f'Position: {data.pose.position}\n')
        # print(f'Rotation: {data.pose.orientation}\n')
        r = R.from_quat([data.pose.orientation.x, data.pose.orientation.y, data.pose.orientation.z, data.pose.orientation.w])
        print(f'Rot Mat: {r.as_matrix()}\n')
        # print(f'Direction Vector: {r.as_matrix()@self.camera_normal}\n')
        t = np.array([[data.pose.position.x, data.pose.position.y, data.pose.position.z]]).T
        im_frame = r.as_matrix()@self.coords.T + t
        print(f'Image Frame {im_frame.T}\n')
        time.sleep(5)

    def pix2im_coords(self, pix):
        y_ = pix[:,0] # y Pixel Coordinates
        x_ = pix[:,1] # x Pixel Coordinates
        x = (x_ - self.cx)/self.fx # x Image Coordinates#
        x = np.reshape(x, (-1,1))
        y = (y_ - self.cy)/self.fy # y Image Coordinates
        y = np.reshape(y, (-1,1))
        sz = np.zeros((pix.shape[0], 1))
        world_coords = np.concatenate((x, y, sz), axis=1)
        return world_coords

    def subscribe_topic(self):
        rate = rospy.Rate(0.2)
        while not rospy.is_shutdown():
            rospy.Subscriber("pose_topic", PoseStamped, self.callback)
            rate.sleep()

if __name__ == '__main__':
    instance = PoseSubscriber()
    instance.subscribe_topic()