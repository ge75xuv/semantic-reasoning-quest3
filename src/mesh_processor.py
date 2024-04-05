#!/usr/bin/env python3

import numpy as np
import trimesh
import matplotlib.pyplot as plt
import pyrender

class MeshProcessor():

    image_size = (722, 718)
    projection_types = ['Orthogonal', 'Perspective']
    projection = projection_types[1]
    fx = 429.92844527
    fy = 427.97185559
    cx = 360.74974559
    cy = 372.04248044
    # cy = 360.74974559
    f = 0.001 # Assumption only

    start_cam_normal = None
    start_frame_pose = None # N x 3 => x,y,z

    def __init__(self):
        self.fuze_trimesh = trimesh.load('src/image_class/mesh/BasicMesh_24-04-05_13-50-42.obj')
        # self.fuze_trimesh = trimesh.load('../mesh/GameGlobal_MeshBasic(Clone)_24-03-07_15-11-03.obj')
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
        self.cy = -self.cy + self.image_size[0] - 1 # Principal Point changes as well, it doesnt change a lot
        sx = np.arange(0,self.image_size[1])
        ygrid, xgrid = np.meshgrid(sy,sx)
        pix_y = np.reshape(ygrid, (-1,1), order='F') # Reshaping into Nx1 vector, F: col major
        pix_x = np.reshape(xgrid, (-1,1), order='F')
        pix = np.concatenate((pix_y, pix_x), axis=1) # Observe pix_y = [0,0,0,0,...,y_max].T and pix_x = [0,1,2,...,xmax,0,1,...].T
        self.pix2im_coords(pix)
    
    def pix2im_coords(self, pix):
        y_ = pix[:,0] # y Pixel Coordinates
        x_ = pix[:,1] # x Pixel Coordinates
        x = (x_ - self.cx)/self.fx # x Normalized Image Coordinates X/Z
        y = (y_ - self.cy)/self.fy # y Normalized Image Coordinates in Y/Z
        if self.projection == 'Perspective':
            x = x*self.f # Conversion from Normalized to Real Image Coordinates
            y = y*self.f # Conversion from Normalized to Real Image Coordinates
        x = np.reshape(x, (-1,1))
        y = np.reshape(y, (-1,1))
        sz = np.ones((pix.shape[0], 1)) * self.f
        self.start_frame_pose = np.concatenate((x, y, sz), axis=1)
        self.calc_pixel_normals()
    
    def calc_pixel_normals(self):
        if self.projection == 'Perspective':
            self.pixel_normals = self.start_frame_pose.copy('C')
            self.pixel_normals[:,2] = self.f
            sum = np.sqrt((self.pixel_normals * self.pixel_normals).sum(axis=1))
            self.pixel_normals = self.pixel_normals/sum[:,None] # To normalize the vectors

    def change_axisz2y(self, point_matrix):
        if point_matrix.shape == (3,1): # If orthogonal Projection
            point_matrix[[1,2],:] = point_matrix[[2,1],:]
            point_matrix = np.tile(point_matrix.T, (self.start_frame_pose.shape[0], 1)) # Repeat camera normal vector N times => N x 3
        else:
            point_matrix[:, [1,2]] = point_matrix[:, [2,1]] # Advanced slicing, beware numpy does soft copy normally
        return point_matrix
    
    def ray_trace(self, world_coords_frame, direction, color=[255, 0, 0, 200]):
        world_coords_frame = self.change_axisz2y(world_coords_frame)
        if direction.shape[1] == 1 and self.projection == 'Orthogonal':
            direction = self.change_axisz2y(direction)
            locations, _, face_idx = self.fuze_trimesh.ray.intersects_location(world_coords_frame, direction, multiple_hits=False)
        elif direction.shape[1] == 3 and self.projection == 'Perspective':
            direction = self.change_axisz2y(direction)
            locations, _, face_idx = self.fuze_trimesh.ray.intersects_location(world_coords_frame, direction, multiple_hits=False)
            # self.fuze_trimesh.visual.face_colors[face_idx] = np.array([[255, 0, 0, 200]])
            v_idx = self.fuze_trimesh.faces[face_idx]
            idx = np.reshape(v_idx, (-1), order='F')
            self.fuze_trimesh.visual.vertex_colors[[idx]] = np.array([color])
        else:
            raise TypeError

        return locations
    
    def display(self):
        try: # you cannot use face colors with smooth mesh
            mesh = pyrender.Mesh.from_trimesh(self.fuze_trimesh)
            scene = pyrender.Scene()
            scene.add(mesh)
            pyrender.Viewer(scene, show_world_axis=True, use_raymond_light=True)
            # There is a bug in the library, press l after display window opens
        except ValueError:
            self.fuze_trimesh.show()
            pass

if __name__ == '__main__':
    instance = MeshProcessor()
    import pdb;pdb.set_trace()
    if True:
        r1 = np.array([[1., 0., 0.],[0., 1., 0.],[0., 0., 1.]])
        theta = -90
        ry = np.array([[np.cos(theta), 0., np.sin(theta)],[0., 1., 0.],[-np.sin(theta), 0., np.cos(theta)]])
        rx = np.array([[1., 0., 0.],[0., np.cos(theta), -np.sin(theta)],[0., np.sin(theta), np.cos(theta)]])
        rot_list = [r1, ry, rx]
        t = np.zeros((3,1))
        t[1,0] = 1.5 # This coordinate must be according to unity so,to change height change y
        for r in rot_list:
            camera_normal = r@instance.start_cam_normal
            direction = (r@instance.pixel_normals.T).T
            world_coords_frame = (r@instance.start_frame_pose.T + t).T # Transposed for matrix mul and transposed back
            loca = instance.ray_trace(world_coords_frame, direction)
            print(loca)
    else:
        pass
    
    instance.display()
