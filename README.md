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
<img width="28" height="28" alt="170" src="https://github.com/user-attachments/assets/41185a89-c81a-4c42-bb5d-a65c59d0b329" />

![Original](images/input/1.png)
* Edge-detected output
<img width="28" height="28" alt="edge_170" src="https://github.com/user-attachments/assets/b73738bf-0fe8-4a94-9dd3-0ac7e352aa68" />



* Original image
<img width="28" height="28" alt="3036" src="https://github.com/user-attachments/assets/a5448327-80cb-4ee2-8d81-18efb7af4ab3" />

* Edge-detected output
<img width="28" height="28" alt="edge_3036" src="https://github.com/user-attachments/assets/74e298b6-26a6-4382-8e11-54f6e9076756" />

Runtime SS
<img width="365" height="198" alt="Screenshot 2026-04-29 141450" src="https://github.com/user-attachments/assets/c0cc84d1-8e63-46b7-baa8-fcaca416683a" />

## Concepts Implemented

Managing GPU memory using cudaMalloc and cudaMemcpy
Designing kernels for 2D image data
Importance of thread and block configuration
Benefits of parallel processing in image tasks

## Author

Tanish Verma
