import numpy as np
import trimesh
import pyrender
import matplotlib.pyplot as plt

# Windows: C:\Users\Tuna\AppData\LocalLow\DefaultCompany\Hello World
# Android: This PC\Quest 3\Internal shared storage\Android\data\com.DefaultCompany.HelloWorld\files

# fuze_trimesh = trimesh.load('SceneMesh(Clone)_24-03-05_10-46-18.obj')
mesh_str = 'BasicMesh_24-04-11_15-33-31.obj'
fuze_trimesh = trimesh.load(mesh_str)
# fuze_trimesh = trimesh.load('GameGlobal Mesh Basic(Clone)_24-03-22_12-32-57.obj')

origin = np.array([[0,0,0]])
direction = np.array([[0,0,-1]])
loc = fuze_trimesh.ray.intersects_location(origin, direction, multiple_hits=False)[0]
z_offset = loc[0,2]
t = np.eye(4)
t[2,3] = -z_offset
# fuze_trimesh.apply_transform(t)
# index_mask = range(2000)
# fuze_trimesh.visual.vertex_colors[[index_mask]] = np.array([[255,0,0,200]])

mesh = pyrender.Mesh.from_trimesh(fuze_trimesh)
scene = pyrender.Scene()
scene.add(mesh)
live_scene = True
pyrender.Viewer(scene, use_raymond_lighting=True, show_world_axis=True, cull_faces=True)
# fuze_trimesh.export('Copy.obj')
txt = input('Is orientation correct y/n?')
if txt == 'n':
    correct_or = False
elif txt == 'y':
    correct_or == True
else:
    input('Not a valid input')

while not correct_or:
    theta = 30 * np.pi/180
    rz = np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta), 0],[0,0,1]])
    print(rz)
    A = np.eye(4)
    A[:3,:3] = rz
    print(A)
    fuze_trimesh.apply_transform(A)
    mesh = pyrender.Mesh.from_trimesh(fuze_trimesh)
    scene = pyrender.Scene()
    scene.add(mesh)
    pyrender.Viewer(scene, use_raymond_lighting=True, show_world_axis=True, cull_faces=True)
    txt = input('Is orientation correct or do you wanna terminate y/n?')
    if txt == 'n':
        correct_or = False
    elif txt == 'y':
        correct_or = True
        txt2 = input('Do you wanna export y/n?')
        if txt2 == 'n':
            break
        elif txt == 'y':
            print('exported')
            fuze_trimesh.export(f'{mesh_str}Copy.obj')
            break
    elif txt == 'q':
        break
    else:
        input('Not a valid input')