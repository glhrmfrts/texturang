# Project description

A procedural texture-creation application based on non-destructive node-based workflow (similar to Quadspinner Gaea but focused on textures).

Use numpy, scipy for algorithms.
Use Pillow for Image manipulation.
Use pygame for the UI and rendering the textures to the screen.

User can create a project that contains multiple textures.

A list of textures in the project with small thumbnail previews is rendered at the left-side of the UI.

At the bottom the Node graph is rendered.

At the center the final texture is rendered.

Each modification triggers a rebuild of the texture that is run on the background using Python's multiprocessing library, keeping the UI responsive at all times.

# Python code guidelines

- Use numpy, scipy for algorithms.
- Use Pillow for Image manipulation.
- Use pygame for the UI and rendering the textures to the screen.
- Write and keep requirements.txt updated for any dependencies.

# Texturang project file

- The texturang project file is a JSON file with extension .txproj