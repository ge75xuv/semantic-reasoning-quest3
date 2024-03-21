#!/usr/bin/env python3

import numpy as np
import trimesh
import pyrender
import matplotlib.pyplot as plt

class MeshProcessor(trimesh.ray.ray_pyembree.RayMeshIntersector):

    live_scene = True

    def __init__(self):
        self.fuze_trimesh = trimesh.load('src/image_class/src/GameGlobal_MeshBasic(Clone)_24-03-07_15-11-03.obj')
        self.scene = self.fuze_trimesh.scene()
        print(self.scene.has_camera)
        # super().__init__(self.fuze_trimesh, scale_to_box=False)

    def new_camera(self, origin, direction):
        camera1 = self.scene.set_camera([0,0,0], -2)
        camera1.focal = [360, 372]
        camera1.resolution = [720, 720]
        location = camera1.to_rays()
        return location
    

if __name__ == '__main__':
    instance = MeshProcessor()
    origin = np.array([[0,0,0]])
    direction = np.array([[0,0,1]])
    a = instance.new_camera(origin, direction)
    print(a)