# Semantic Reasoning

## Getting Started

This branch is only for visualizing the mesh and correcting if needed so that you can directly use a correct mesh on the Linux side. After running the HelloWorld.apk, the mesh will be saved in the headset standard folders. Copy and paste it here. Visualize it with MeshVisualizer(change the mesh_str to the correct one). I experienced some problems with the orientation of the mesh. Even though I started the scanning looking forward to the wall, the mesh orientation is rotated slightly to the left. Therefore, there is a correction loop with user interaction.

```
pip install numpy trimesh pyrender
```