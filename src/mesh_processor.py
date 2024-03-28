#!/usr/bin/env python3

import numpy as np
import trimesh
import matplotlib.pyplot as plt

class MeshProcessor():

    image_size = (722, 718)
    fx = 429.92844527
    fy = 427.97185559
    cx = 360.74974559
    cy = 372.04248044
    f = 0.001 # Assumption only
    sx = fx/f
    sy = fy/f

    start_cam_normal = None
    start_frame_pose = None # N x 3 => x,y,z

    def __init__(self):
        self.fuze_trimesh = trimesh.load('src/image_class/mesh/GameGlobal Mesh Basic(Clone)_24-03-22_12-32-57.obj')
        # self.fuze_trimesh = trimesh.load('mesh/GameGlobal_MeshBasic(Clone)_24-03-07_15-11-03.obj')
        self.fuze_trimesh.use_embree = True
        self.start_cam_normal = np.array([[0, 0, 1]]).T # vector [0; 0; 1] since z is the forwards direction.
        self.correct_coord_origin()
        self.cam_pixel_grid()
    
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
        sy = -sy + self.image_size[0] - 1 # Pixel coordinate origin is changed from top left to bottom left
        sx = np.arange(0,self.image_size[1])
        ygrid, xgrid = np.meshgrid(sy,sx)
        pix_y = np.reshape(ygrid, (-1,1), order='F') # Reshaping into Nx1 vector, F: col major
        pix_x = np.reshape(xgrid, (-1,1), order='F')
        pix = np.concatenate((pix_y, pix_x), axis=1)
        self.pix2im_coords(pix)
    
    def pix2im_coords(self, pix):
        y_ = pix[:,0] # y Pixel Coordinates
        x_ = pix[:,1] # x Pixel Coordinates
        x = (x_ - self.cx)/self.fx # x Normalized Image Coordinates X/Z
        # x = x*self.f # Conversion from Normalized to Real Image Coordinates
        x = np.reshape(x, (-1,1))
        y = (y_ - self.cy)/self.fy # y Normalized Image Coordinates in Y/Z
        # y = y*self.f # Conversion from Normalized to Real Image Coordinates
        y = np.reshape(y, (-1,1))
        sz = np.zeros((pix.shape[0], 1))
        self.start_frame_pose = np.concatenate((x, y, sz), axis=1)
    
    def change_framez2y(self, camera_normal, world_coords_frame):
        buffer_z = camera_normal[2,0]
        camera_normal[2,0] = camera_normal[1,0]
        camera_normal[1,0] = buffer_z

        buffer_z = world_coords_frame[:,2]
        world_coords_frame[:,2] = world_coords_frame[:,1]
        world_coords_frame[:,1] = buffer_z
        return camera_normal, world_coords_frame
    
    def ray_trace(self, camera_normal, world_coords_frame):
        assert camera_normal.shape == (3,1)
        assert world_coords_frame.shape[1] == 3
        camera_normal, world_coords_frame = self.change_framez2y(camera_normal, world_coords_frame)
        direction = np.tile(camera_normal.T, (world_coords_frame.shape[0], 1)) # Repeat camera normal vector N times => N x 3
        locations, _, face_idx = self.fuze_trimesh.ray.intersects_location(world_coords_frame, direction, multiple_hits=False)
        self.fuze_trimesh.visual.face_colors[face_idx] = np.array([[255, 0, 0, 100]])
        return locations
    
    def display(self):
        self.fuze_trimesh.show()

if __name__ == '__main__':
    instance = MeshProcessor()
    print(instance.start_frame_pose)
    if True:
        r1 = np.array([[1., 0., 0.],[0., 1., 0.],[0., 0., 1.]])
        theta = -90
        ry = np.array([[np.cos(theta), 0., np.sin(theta)],[0., 1., 0.],[-np.sin(theta), 0., np.cos(theta)]])
        rx = np.array([[1., 0., 0.],[0., np.cos(theta), -np.sin(theta)],[0., np.sin(theta), np.cos(theta)]])
        rot_list = [r1, ry, rx]
        t = np.zeros((3,1))
        t[2,0] = 1.5
        for r in rot_list:
            camera_normal = r@instance.start_cam_normal
            world_coords_frame = (r@instance.start_frame_pose.T + t).T # Transposed for matrix mul and transposed back
            loca = instance.ray_trace(camera_normal, world_coords_frame)
            print(loca)
    else:
        pass
    
    instance.display()
