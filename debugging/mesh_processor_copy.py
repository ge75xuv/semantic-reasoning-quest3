#!/usr/bin/env python3

import time
import numpy as np
import trimesh
import pyrender
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
import rospy
from geometry_msgs.msg import PoseStamped
from image_class.srv import Pose

class MeshProcessor():

    image_size = (722, 718)
    projection_types = ['Orthogonal', 'Perspective']
    projection = projection_types[1]
    fx = 429.92844527
    fy = 427.97185559
    cx = 360.74974559
    cy = 372.04248044
    f = 0.001 # Assumption only

    start_cam_normal = None
    start_frame_pose = None # N x 3 => x,y,z

    def __init__(self):
        self.fuze_trimesh = trimesh.load('src/image_class/mesh/GameGlobal_MeshBasic(Clone)_24-03-07_15-11-03.obj', 'obj')
        # self.fuze_trimesh = trimesh.load('src/GameGlobal_MeshBasic(Clone)_24-03-07_15-11-03.obj')
        self.fuze_trimesh.use_embree = True
        self.start_cam_normal = np.array([[0, 0, 1]]).T # vector [0; 0; 1] since z is the forwards direction.
        self.correct_coord_origin()
        self.cam_pixel_grid()
        rospy.init_node('debug_listener')
        # rospy.wait_for_service('/pose_service')
    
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
        pix = np.reshape(ygrid, (-1,1), order='F') # Reshaping into Nx1 vector, F: col major
        xgrid = np.reshape(xgrid, (-1,1), order='F')
        pix = np.concatenate((pix, xgrid), axis=1)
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
        sz = np.zeros((pix.shape[0], 1))
        self.start_frame_pose = np.concatenate((x, y, sz), axis=1)
        self.calc_pixel_normals()
    
    def calc_pixel_normals(self):
        if self.projection == 'Perspective':
            self.pixel_normals = self.start_frame_pose.copy('C')
            self.pixel_normals[:,2] = self.f
            sum = np.sqrt((self.pixel_normals * self.pixel_normals).sum(axis=1))
            self.pixel_normals = self.pixel_normals/sum[:,None] # To normalize the vectors

    def change_axisz2y(self, point_matrix):
        if point_matrix.shape == (3,1):
            point_matrix[[1,2],:] = point_matrix[[2,1],:]
            point_matrix = np.tile(point_matrix.T, (self.start_frame_pose.shape[0], 1)) # Repeat camera normal vector N times => N x 3
        else:
            point_matrix[:, [1,2]] = point_matrix[:, [2,1]] # Advanced slicing, beware numpy does soft copy in this case
        return point_matrix
    
    def ray_trace(self, world_coords_frame, direction):
        world_coords_frame = self.change_axisz2y(world_coords_frame)
        if direction.shape[1] == 1 and self.projection == 'Orthogonal':
            direction = self.change_axisz2y(direction)
            locations, _, face_idx = self.fuze_trimesh.ray.intersects_location(world_coords_frame, direction, multiple_hits=False)
        elif direction.shape[1] == 3 and self.projection == 'Perspective':
            direction = self.change_axisz2y(direction)
            locations, ray_idx, face_idx = self.fuze_trimesh.ray.intersects_location(world_coords_frame, direction, multiple_hits=True)
            face_idx = self.remove_faces_hit_after3(ray_idx, face_idx)
            v_idx = self.fuze_trimesh.faces[face_idx]
            idx = np.reshape(v_idx, (-1), order='F')
            self.fuze_trimesh.visual.vertex_colors[[idx]] = np.array([[255, 0, 0, 200]])
        else:
            raise TypeError

        return locations, ray_idx, face_idx
    
    def remove_faces_hit_after3(self, ray_idx, face_idx):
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
        print(face_idx.shape)
        import pdb;pdb.set_trace()
        face_idx = np.concatenate((faces_hit_1, faces_hit_2), axis=0)
        print(face_idx.shape)

        # double_hits = rays_plus2_hits[msk]
        # faces_double_hits = faces_hit_after1[msk]
        return face_idx
    
    def subscribe_topics(self):
        # rospy.Subscriber("pose_topic", PoseStamped, self.callback)
        pose_client = rospy.ServiceProxy("/pose_service", Pose)
        pose_response = pose_client(True)
        self.position = pose_response.position
        self.orientation = pose_response.orientation
        self.client_process()
        # rospy.spin()
    
    def callback(self,data):
        self.r = R.from_quat([data.pose.orientation.x, data.pose.orientation.y, data.pose.orientation.z, data.pose.orientation.w]).as_matrix()
        self.t = np.array([[data.pose.position.x, data.pose.position.y, data.pose.position.z]]).T
        camera_normal = self.r@instance.start_cam_normal
        world_coords_frame = (self.r@instance.start_frame_pose.T + self.t).T # Transposed for matrix mul and transposed back
        loca = self.ray_trace(world_coords_frame)
        print(self.r)

    def client_process(self):
        self.t = np.array([self.position]).T
        self.r = R.from_quat(self.orientation).as_matrix()
        # direction = self.r@self.start_cam_normal
        direction = (self.r@self.pixel_normals.T).T
        world_coords_frame = (self.r@self.start_frame_pose.T + self.t).T
        self.ray_trace(world_coords_frame, direction)
    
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
    if True:
        r1 = np.array([[1., 0., 0.],[0., 1., 0.],[0., 0., 1.]])
        theta = -90
        ry = np.array([[np.cos(theta), 0., np.sin(theta)],[0., 1., 0.],[-np.sin(theta), 0., np.cos(theta)]])
        rx = np.array([[1., 0., 0.],[0., np.cos(theta), -np.sin(theta)],[0., np.sin(theta), np.cos(theta)]])
        rot_list = [ry]
        t = np.zeros((3,1))
        t[1,0] = 1.7
        for r in rot_list:
            camera_normal = (r@instance.pixel_normals.T).T
            world_coords_frame = (r@instance.start_frame_pose.T + t).T # Transposed for matrix mul and transposed back
            loca, ray_idx, face_idx = instance.ray_trace(world_coords_frame, camera_normal)
    else:
        rate = rospy.Rate(10)
        while not rospy.is_shutdown():
            instance.subscribe_topics()
            instance.display()
            rate.sleep()
    instance.display()
