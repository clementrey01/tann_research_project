# Synchrotron analysis

This directory contains the codes to analyze synchrotron data, some synchrotron images, and a README file.

## How to open RAW images

All images are RAW images, which can be opened with `ImageJ` or `FIJI`. Here are the following dimensions of the images :

- **2D images** : 
  - `graded_section.raw` : 8-bit grayscale, 2048x9740 pixels
  - `image.raw` : 8-bit grayscale, 320x267 pixels 
- **3D images** :
  - `image.raw` : 8-bit grayscale, 320x267 pixels, 300 slices.


## How to analyze RAW images

All codes can be found in `Data analysis codes`. 2D images can be analzed with the code `image_analysis_2d.py`, and 3D images can be analyzed with the code `image_analysis_short.py`. 

The codes should be ready to use. Only the width and height of images, and the path to the files and folder, needs to be changed. They are located at the end of the files.