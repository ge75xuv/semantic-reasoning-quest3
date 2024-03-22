#!/usr/bin/env python3

import numpy as np
import trimesh
import pyrender
import matplotlib.pyplot as plt

class MeshProcessor():

    live_scene = True
    image_size = (722, 718)
    fx = 429.92844527
    fy = 427.97185559
    cx = 360.74974559
    cy = 372.04248044

    def __init__(self):
        self.fuze_trimesh = trimesh.load('src/image_class/src/GameGlobal_MeshBasic(Clone)_24-03-07_15-11-03.obj')
        # self.fuze_trimesh = trimesh.load('src/GameGlobal_MeshBasic(Clone)_24-03-07_15-11-03.obj')
        self.fuze_trimesh.use_embree = True
        self.camera_normal = np.array([[0, 0, 1]]).T # vector [0; 0; 1] since z is the forwards direction.
        self.correct_coord_origin()
        self.cam_pixel_grid()
        self.change_framez2y()
    
    def correct_coord_origin(self):
        origin = np.array([[0,0,0]])
        direction = np.array([[0,0,-1]])
        loc = self.fuze_trimesh.ray.intersects_location(origin, direction, multiple_hits=False)[0]
        z_offset = loc[0,2]
        t = np.eye(4)
        t[2,3] = -z_offset
        self.fuze_trimesh.apply_transform(t)

    def cam_pixel_grid(self):
        sy = np.arange(0,self.image_size[0])
        # sy = -sy + self.image_size[0] - 1 # Pixel coordinate origin is changed from top left to bottom left
        sx = np.arange(0,self.image_size[1])
        ygrid, xgrid = np.meshgrid(sy,sx)
        pix = np.reshape(ygrid, (-1,1), order='F') # Reshaping into Nx1 vector, F: col major
        xgrid = np.reshape(xgrid, (-1,1), order='F')
        pix = np.concatenate((pix, xgrid), axis=1)
        self.pix2im_coords(pix)
    
    def pix2im_coords(self, pix):
        y_ = pix[:,0] # y Pixel Coordinates
        x_ = pix[:,1] # x Pixel Coordinates
        x = (x_ - self.cx)/self.fx # x Image Coordinates#
        x = np.reshape(x, (-1,1))
        y = (y_ - self.cy)/self.fy # y Image Coordinates
        y = np.reshape(y, (-1,1))
        sz = np.zeros((pix.shape[0], 1))
        self.world_coords = np.concatenate((x, y, sz), axis=1)
    
    def change_framez2y(self):
        self.camera_normal = np.array([[0,1,0]]).T
        buffer_z = self.world_coords[:,2]
        self.world_coords[:,2] = self.world_coords[:,1]
        self.world_coords[:,1] = buffer_z
    
    def ray_trace(self, origin, direction):
        locations, _, face_idx = self.fuze_trimesh.ray.intersects_location(origin, direction, multiple_hits=False)
        self.fuze_trimesh.visual.face_colors[face_idx] = np.array([[255, 0, 0, 100]])
        return locations
    
    def display(self):
        self.fuze_trimesh.show()

if __name__ == '__main__':
    instance = MeshProcessor()
    r1 = np.array([[1., 0., 0.],[0., 1., 0.],[0., 0., 1.]])
    theta = -90
    ry = np.array([[np.cos(theta), 0., np.sin(theta)],[0., 1., 0.],[-np.sin(theta), 0., np.cos(theta)]])
    rx = np.array([[1., 0., 0.],[0., np.cos(theta), -np.sin(theta)],[0., np.sin(theta), np.cos(theta)]])
    rot_list = [r1]
    t = np.zeros((3,1))
    for r in rot_list:
        camera_normal = r@instance.camera_normal
        world_coords = r@instance.world_coords.T + t
        origin = world_coords.T
        direction = np.tile(camera_normal.T, (origin.shape[0], 1))
        # origin = np.array([[0,0,0]])
        # direction = np.array([[0,0,1]])
        loca = instance.ray_trace(origin, direction)
        print(loca)
    instance.display()