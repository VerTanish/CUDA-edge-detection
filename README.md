# CUDA Batch Image Edge Detection

## Overview

This project implements a GPU-accelerated image processing pipeline using CUDA.
It processes a large number of images and applies:

* Grayscale conversion
* Sobel edge detection

The goal is to demonstrate parallel processing on the GPU for handling hundreds of images efficiently.

---

## Features

* Batch processing of 100+ images in a single run
* CUDA-based parallel kernels
* Automatic input to output pipeline
* Works with PNG and JPG images
* Command-line interface (CLI)

---

## How It Works

Each image is processed through the following steps:

1. Load image on CPU
2. Transfer image to GPU memory
3. Apply CUDA kernels:

   * rgb2gray: converts image to grayscale
   * sobel: detects edges
4. Transfer result back to CPU
5. Save processed image

---

## Project Structure

```
.
├── main.cu
├── Makefile
├── run.sh
├── stb_image.h
├── stb_image_write.h
├── images/
│   ├── input/
│   ├── output/
```

---

## Requirements

* CUDA Toolkit
* nvcc compiler
* C++17 support

Check installation:

```
nvcc --version
```

---

## Build Instructions

```
make
```

---

## Run Instructions

```
./app images/input images/output
```

Or:

```
./run.sh
```

---

## Dataset

This project uses the MNIST PNG dataset, which contains hundreds of handwritten digit images.

Input images should be placed in:

```
images/input/
```

---

## Output

Processed images are saved in:

```
images/output/
```

Each output image contains the edge-detected version of the input.

---

## Example Execution

```
Processed: images/input/img1.png
Processed: images/input/img2.png
...
Total images processed: 200
```

---

## GPU Implementation Details

### Kernel 1: rgb2gray

* Converts RGB image to grayscale
* Each thread processes one pixel

### Kernel 2: sobel

* Applies Sobel operator for edge detection
* Uses neighboring pixels to compute gradients

---

## Results

* Successfully processed hundreds of images in a single execution
* Demonstrates parallel speedup using GPU
* Efficient pixel-level computation

---

## Sample Results

* Original image
![Original](images/input/1.png)
* Edge-detected output
![Edge Result](images/output/edge_1.png)


* Original image
![Original](images/input/54.png)
* Edge-detected output
![Edge Result](images/output/edge_54.png)

## Author

Tanish Verma
