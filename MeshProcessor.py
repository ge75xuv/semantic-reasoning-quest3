import numpy as np
import trimesh
import pyrender
import matplotlib.pyplot as plt

# Windows: C:\Users\Tuna\AppData\LocalLow\DefaultCompany\Hello World
# Android: This PC\Quest 3\Internal shared storage\Android\data\com.DefaultCompany.HelloWorld\files

# fuze_trimesh = trimesh.load('SceneMesh(Clone)_24-03-05_10-46-18.obj')
fuze_trimesh = trimesh.load('BasicMesh_24-04-05_13-50-42.obj')
# fuze_trimesh = trimesh.load('GameGlobal Mesh Basic(Clone)_24-03-22_12-32-57.obj')

origin = np.array([[0,0,0]])
direction = np.array([[0,0,-1]])
loc = fuze_trimesh.ray.intersects_location(origin, direction, multiple_hits=False)[0]
z_offset = loc[0,2]
t = np.eye(4)
t[2,3] = -z_offset
fuze_trimesh.apply_transform(t)

mesh = pyrender.Mesh.from_trimesh(fuze_trimesh)
scene = pyrender.Scene()
scene.add(mesh)
live_scene = True

if live_scene:
    pyrender.Viewer(scene, use_raymond_lighting=True, show_world_axis=True, cull_faces=True)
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