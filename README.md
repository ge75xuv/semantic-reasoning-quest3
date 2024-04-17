# Semantic Reasoning

## Getting Started

This a library for processing a scene mesh with the feed from meta quest 3. The main branch is designed for running everything on the ROS environment whereas the branch Tuna contains mesh adjuster which can be run on the Windows to adjust and visualize the mesh if necessary. Detailed explanation for windows is below.


The idea of this package is to extract the scene mesh from the headset using a Unity App, and label this mesh. 
Note: Labelling is done online. 
To label this mesh, the passthrough is needed so you cast the passthrough to chrome browser on Linux and screenshot the are of passthrough, thus you get the live feed.
You also need headset position which you get with Unity app and ROS#.
Finally, you put the live feed and camera pose into the image segmentation library and at the end get the labeled mesh.



Required libraries are under Requirements.txt, however it is easier to do:

```
python -m pip install numpy matplotlib trimesh pyrender scikit-learn scipy cv2 'git+https://github.com/facebookresearch/detectron2.git' pyglet==1.5.28
```

## ROS Environment

In the project space, clone the repo as following since the project is created as a ros package

```
mkdir src
cd src
git clone ...
```
Install rosbridge_suite
```
sudo apt-get install ros-<rosdistro>-rosbridge-server
```
After building and sourcing the devel, package is ready to use.

## Mesh Extraction

To generate proper mesh, restart the headset and create a new scene.

Note: Always start scanning in one specific postion thus you can mark the pose and start the unity application in that very same posisiton. A little misalignments can cause huge projection errors.

After the scan, run HelloWorld.apk on the headset and press the right trigger(theoretically the most of the buttons work), the mesh is extracted as .obj file to the PC\Quest3\Android\data\com.DefaultCompany.HellowWorld\files, copy it from there and paste into the repo on the Windows side. Run the python script on the Windows side (Change the mesh str first to load the correct mesh) to see if the orientation is correct, if not, you can change it with the script.

## MeshProcessor

Transfer the mesh to Linux environment. I use git. Put the mesh into /image_class/mesh/ folder and give the relative path into the mesh_str in mesh_processor.py
You can also choose to have different options such as multiple hits for rays or device tracking. Be careful, the mesh names end with *Copy.obj are rotated on Windows side to align the coordinate systems and the mesh names end with Processed.obj are already painted.

## ScreenSeg

The main function is in the screen_panoptcs_seg.py under the class ScreenSeg. It inherits Detector2 and MeshProcessor

## ObjectDict

You can change the objects you want to detect or the colors in object_dict.py. Be careful, the dictionary keys should match the numbers of detectron, and only the predefined classes can be added to the dcitionary. See https://gist.github.com/AruniRC/7b3dadd004da04c80198557db5da4bda

## ScreenServer

It runs a ROS node to capture the screen and advertises as a service, you can change the frame size in it. 
Be careful the mon assumes to have double screen to the right.

## PoseSubscriberServer

It runs a node subscribing to the pose topic via websockets. It gets the actual pose of the headset and advertises as a service.

## Runnig the code
```
run roscore
run websocket (roslaunch rosbridge_server rosbridge_websocket.launch)

Cast the headset to a webserver, and open the webpage on Linux.
run screen_server.py
The screen record window should show exactly the headset casting.

Open MyProject on Unity Editor. Using Quest Link press play button. You should see the passthrough. Then recenter the coordinate system so that it aligns with the scene scanning center.
run pose_subscriber_server.py

run screen_panoptcs_seg.py
```
***
