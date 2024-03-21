#!/usr/bin/env python3

import numpy as np
import trimesh
import pyrender
import matplotlib.pyplot as plt

class MeshProcessor(trimesh.ray.ray_pyembree.RayMeshIntersector):

    live_scene = True
    image_size = (722, 718)
    fx = 429.92844527
    fy = 427.97185559
    cx = 360.74974559
    cy = 372.04248044

    def __init__(self):
        # self.fuze_trimesh = trimesh.load('src/image_class/src/GameGlobal_MeshBasic(Clone)_24-03-07_15-11-03.obj')
        self.fuze_trimesh = trimesh.load('src/GameGlobal_MeshBasic(Clone)_24-03-07_15-11-03.obj')
        super().__init__(self.fuze_trimesh, scale_to_box=False)
        self.camera_normal = np.array([[0, 0, 1]]).T # vector [0; 0; 1] since z is the forwards direction.
        sy = np.arange(0,self.image_size[0])
        sx = np.arange(0,self.image_size[1])
        ygrid, xgrid = np.meshgrid(sy,sx)
        pix = np.reshape(ygrid, (-1,1), order='F') # REshaping into Nx1 vector, F: col major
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
    
    def ray_trace(self, origin, direction):
        locations, _, face_idx = self.intersects_location(origin, direction, multiple_hits=False)
        self.fuze_trimesh.visual.face_colors[face_idx] = np.array([[255, 0, 0, 100]])
        self.fuze_trimesh.show()
        return locations
    
    def display(self):
        mesh = pyrender.Mesh.from_trimesh(self.fuze_trimesh)
        scene = pyrender.Scene()
        scene.add(mesh)
        if self.live_scene:
            pyrender.Viewer(scene, use_raymond_lighting=True, show_world_axis=True)

        else:
            camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0, aspectRatio=1.0)
            s = np.sqrt(2)/2
            camera_pose = np.array([
            [0.0, -s,   s,   0.3],
            [1.0,  0.0, 0.0, 0.0],
            [0.0,  s,   s,   0.35],
            [0.0,  0.0, 0.0, 1.0],
            ])
            scene.add(camera, pose=camera_pose)
            light = pyrender.SpotLight(color=np.ones(3), intensity=3.0,
                                    innerConeAngle=np.pi/16.0,
                                    outerConeAngle=np.pi/6.0)
            scene.add(light, pose=camera_pose)
            r = pyrender.OffscreenRenderer(400, 400)
            color, depth = r.render(scene)
            plt.figure()
            plt.subplot(1,2,1)
            plt.axis('off')
            plt.imshow(color)
            plt.subplot(1,2,2)
            plt.axis('off')
            plt.imshow(depth, cmap=plt.cm.gray_r)
            plt.show()

if __name__ == '__main__':
    instance = MeshProcessor()
    r = np.array([[1., 0., 0.],[0., 1., 0.],[0., 0., 1.]])
    t = np.zeros((3,1))
    instance.camera_normal = r@instance.camera_normal
    instance.world_coords = r@instance.world_coords.T + t
    origin = instance.world_coords.T
    direction = np.tile(instance.camera_normal.T, (origin.shape[0], 1))
    # origin = np.array([[0,0,0]])
    # direction = np.array([[0,0,1]])
    loca = instance.ray_trace(origin, direction)
    print(loca)
    # instance.display()