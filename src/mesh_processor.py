#!/usr/bin/env python3

import threading
import copy

import numpy as np
import trimesh
import matplotlib.pyplot as plt
import pyrender
from sklearn.cluster import KMeans

class MeshProcessor():

    image_size = (722, 718)
    projection_types = ['Orthogonal', 'Perspective']
    projection = projection_types[1]
    tracking_types = ['Device', 'Floor']
    tracking = tracking_types[0]
    multiple_hits = True
    fx = 429.92844527
    fy = 427.97185559
    cx = 360.74974559
    cy = 372.04248044
    # cy = 360.74974559
    f = 0.001 # Assumption only

    start_cam_normal = None
    start_frame_pose = None # N x 3 => x,y,z

    def __init__(self):
        self.mesh_str = 'src/image_class/mesh/BasicMesh_24-04-11_15-33-31Copy.obj'
        self.fuze_trimesh = trimesh.load(self.mesh_str)
        # self.debug_mesh = trimesh.load('src/image_class/mesh/BasicMesh_24-04-05_13-50-42.obj')
        # self.fuze_trimesh = trimesh.load('../mesh/GameGlobal_MeshBasic(Clone)_24-03-07_15-11-03.obj')
        self.fuze_trimesh.use_embree = True
        self.lock = threading.Lock() # Thread lock is created for the threading in the main
        if self.tracking == 'Floor':
            self.correct_coord_origin() # If the headset tracking is on the floor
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
        point_matrix[:, [1,2]] = point_matrix[:, [2,1]] # Advanced slicing, beware numpy does soft copy normally
        return point_matrix
    
    def ray_trace(self, world_coords_frame, direction, color=[255, 0, 0, 200]):
        world_coords_frame = self.change_axisz2y(world_coords_frame)
        # Ray Tracing
        direction = self.change_axisz2y(direction)
        locations, ray_idx, face_idx = self.fuze_trimesh.ray.intersects_location(world_coords_frame, direction, multiple_hits=self.multiple_hits)
        # Full object coverage
        if self.multiple_hits:
            face_idx = self.remove_faces_hit_after2(ray_idx, face_idx)
        # Get vertices
        v_idx = self.fuze_trimesh.faces[face_idx]
        idx = np.reshape(v_idx, (-1), order='F')
        vertices = self.fuze_trimesh.vertices[idx]
        # Vertex Clustering
        idx_msk = self.cluster_vertices(vertices)
        idx = idx[idx_msk]
        # Coloring
        with self.lock:
            # v_idx = np.reshape(v_idx, (-1), order='F')
            # print(f'IDX SHAPE: {idx.shape} and V_IDX SHAPE: {v_idx.shape}')
            # self.debug_mesh.visual.vertex_colors[v_idx] = np.array([color])
            self.fuze_trimesh.visual.vertex_colors[idx] = np.array(color)
        return locations
    
    def remove_faces_hit_after2(self, ray_idx, face_idx):
        # Find out the rays with multiple hits
        unique_idx = np.unique(ray_idx, return_index=True)[1]
        msk = np.zeros_like(ray_idx, dtype=bool)
        msk[unique_idx] = True
        rays_plus2_hits = ray_idx[~msk]
        faces_hit_1 = face_idx[msk]
        faces_hit_after1 = face_idx[~msk]
        # Among the rays with multiple hits, find out the multiple hits and eliminate.
        unique_idx2 = np.unique(rays_plus2_hits, return_index=True)[1],
        msk = np.zeros_like(rays_plus2_hits, dtype=bool)
        msk[unique_idx2] = True
        rays_plus3_hits = rays_plus2_hits[~msk]
        faces_hit_2 = faces_hit_after1[msk]
        faces_hit_after2 = faces_hit_after1[~msk]
        face_idx = np.concatenate((faces_hit_1, faces_hit_2), axis=0)
        return face_idx
    
    def cluster_vertices(self, vertices):
        data_points = vertices[:,:2] # Keep the x and y coordinates and leave the height z
        kmeans = KMeans(n_clusters=2, random_state=0, n_init="auto", max_iter=300).fit(data_points)
        cntr0 = kmeans.cluster_centers_[0]
        cntr1 = kmeans.cluster_centers_[1]
        dist0 = cntr0[0] **2 + cntr0[1] **2
        dist1 = cntr1[0] **2 + cntr1[1] **2
        if dist0 < dist1:
            return kmeans.labels_ == 0
        else:
            return kmeans.labels_ == 1

    def display(self, export=False):
        try: # you cannot use face colors with smooth mesh
            mesh = pyrender.Mesh.from_trimesh(self.fuze_trimesh)
            scene = pyrender.Scene()
            scene.add(mesh)
            pyrender.Viewer(scene, show_world_axis=True, use_raymond_light=True)
            
            # mesh2 = pyrender.Mesh.from_trimesh(self.debug_mesh)
            # scene2 = pyrender.Scene()
            # scene2.add(mesh2)
            # pyrender.Viewer(scene2, show_world_axis=True, use_raymond_light=True)
            # There is a bug in the library, press l after display window opens
            txt = input('Export y/n?')
            if txt == 'y':
                export = True
            elif txt == 'n':
                export = False
            else:
                print('Invalid Input!')
            if export:
                self.fuze_trimesh.export(f'{self.mesh_str.split(".")[0]}Processed4.obj')
        except ValueError:
            self.fuze_trimesh.show()


if __name__ == '__main__':
    instance = MeshProcessor()
    import pdb;pdb.set_trace()
    if True:
        r1 = np.array([[1., 0., 0.],[0., 1., 0.],[0., 0., 1.]])
        theta = 90 * np.pi/180
        ry = np.array([[np.cos(theta), 0., np.sin(theta)],[0., 1., 0.],[-np.sin(theta), 0., np.cos(theta)]])
        rx = np.array([[1., 0., 0.],[0., np.cos(theta), -np.sin(theta)],[0., np.sin(theta), np.cos(theta)]])
        rot_list = [r1, ry, rx]
        t = np.zeros((3,1))
        t[1,0] = 1.5 # This coordinate must be according to unity so,to change height change y
        for r in rot_list:
            direction = (r@instance.pixel_normals.T).T
            world_coords_frame = (r@instance.start_frame_pose.T + t).T # Transposed for matrix mul and transposed back
            loca = instance.ray_trace(world_coords_frame, direction)
    else:
        pass
    
    instance.display()
