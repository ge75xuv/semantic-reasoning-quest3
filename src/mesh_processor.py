#!/usr/bin/env python3

import numpy as np
import trimesh
import pyrender
import matplotlib.pyplot as plt

class MeshProcessor(trimesh.ray.ray_pyembree.RayMeshIntersector):

    live_scene = True

    def __init__(self):
        self.fuze_trimesh = trimesh.load('src/image_class/src/GameGlobal_MeshBasic(Clone)_24-03-07_15-11-03.obj')
        super().__init__(self.fuze_trimesh, scale_to_box=False)

    def ray_trace(self, origin, direction):
        location = super().intersects_location(origin, direction, multiple_hits=False)
        return location
    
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
    origin = np.array([[0,0,0]])
    direction = np.array([[0,0,1]])
    loca = instance.ray_trace(origin, direction)
    print(loca)
    # instance.display()