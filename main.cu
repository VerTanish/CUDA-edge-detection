#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <cuda_runtime.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

using namespace std;
namespace fs = std::filesystem;

__global__ void rgb2gray(unsigned char* input, unsigned char* gray,
                         int width, int height, int channels) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = (y * width + x) * channels;

        unsigned char r = input[idx];
        unsigned char g = input[idx + 1];
        unsigned char b = input[idx + 2];

        gray[y * width + x] = 0.299f*r + 0.587f*g + 0.114f*b;
    }
}

__global__ void sobel(unsigned char* input, unsigned char* output,
                      int width, int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && y > 0 && x < width - 1 && y < height - 1) {

        int gx =
            -input[(y-1)*width + (x-1)] - 2*input[y*width + (x-1)] - input[(y+1)*width + (x-1)] +
             input[(y-1)*width + (x+1)] + 2*input[y*width + (x+1)] + input[(y+1)*width + (x+1)];

        int gy =
            -input[(y-1)*width + (x-1)] - 2*input[(y-1)*width + x] - input[(y-1)*width + (x+1)] +
             input[(y+1)*width + (x-1)] + 2*input[(y+1)*width + x] + input[(y+1)*width + (x+1)];

        int val = min(255, abs(gx) + abs(gy));
        output[y * width + x] = val;
    }
}

void processImage(const string& inputPath, const string& outputPath) {

    int width, height, channels;
    unsigned char* img = stbi_load(inputPath.c_str(), &width, &height, &channels, 3);

    if (!img) {
        cout << "Failed to load: " << inputPath << endl;
        return;
    }

    size_t rgbSize = width * height * 3;
    size_t graySize = width * height;

    unsigned char *d_rgb, *d_gray, *d_out;

    cudaMalloc(&d_rgb, rgbSize);
    cudaMalloc(&d_gray, graySize);
    cudaMalloc(&d_out, graySize);

    cudaMemcpy(d_rgb, img, rgbSize, cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);

    rgb2gray<<<grid, block>>>(d_rgb, d_gray, width, height, 3);
    sobel<<<grid, block>>>(d_gray, d_out, width, height);

    vector<unsigned char> output(graySize);
    cudaMemcpy(output.data(), d_out, graySize, cudaMemcpyDeviceToHost);

    stbi_write_png(outputPath.c_str(), width, height, 1, output.data(), width);

    cudaFree(d_rgb);
    cudaFree(d_gray);
    cudaFree(d_out);
    stbi_image_free(img);

    cout << "Processed: " << inputPath << endl;
}


int main(int argc, char** argv) {

    if (argc < 3) {
        cout << "invalid use: ./app <input_folder> <output_folder>\n";
        return 1;
    }

    string inputFolder = argv[1];
    string outputFolder = argv[2];

    int count = 0;

    for (const auto& entry : fs::directory_iterator(inputFolder)) {

        string inputPath = entry.path().string();
        string filename = entry.path().filename().string();
        string outputPath = outputFolder + "/edge_" + filename;

        processImage(inputPath, outputPath);
        count++;
    }

    cout << "Total images processed: " << count << endl;

    return 0;
}