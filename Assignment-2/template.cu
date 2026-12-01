#include <iostream>
#include <vector>
#include <fstream>
#include <cuda_runtime.h>
#include <cmath>
#include <chrono>

#define TILE_SIZE 16

using namespace std;

__global__ void multiply(int* A, int* B, int* C, int n1, int m1, int n2, int m2){
    __shared__ int tileA[TILE_SIZE][TILE_SIZE];
    __shared__ int tileB[TILE_SIZE][TILE_SIZE];

    int blockTile_x = blockIdx.x;
    int blockTile_y = blockIdx.y;
    int global_x = blockIdx.x * TILE_SIZE + threadIdx.x;
    int global_y = blockIdx.y * TILE_SIZE + threadIdx.y;

    int sum = 0;
    for(int tile_idx = 0; tile_idx < (m1+TILE_SIZE-1)/TILE_SIZE; tile_idx++){
        if(global_x < n1 && tile_idx*TILE_SIZE + threadIdx.y < m1)
            tileA[threadIdx.x][threadIdx.y] = A[global_x*m1 + tile_idx*TILE_SIZE + threadIdx.y];
        else
            tileA[threadIdx.x][threadIdx.y] = 0;
        if(tile_idx*TILE_SIZE + threadIdx.x < n2 && global_y < m2)
            tileB[threadIdx.x][threadIdx.y] = B[(tile_idx*TILE_SIZE + threadIdx.x)*m2 + global_y];
        else
            tileB[threadIdx.x][threadIdx.y] = 0;
        __syncthreads();
        for(int k = 0;k<TILE_SIZE;k++){
            sum += tileA[threadIdx.x][k] * tileB[k][threadIdx.y];
        }
        __syncthreads();
    }
    if (global_x < n1 && global_y < m2) C[global_x*m2+global_y] = sum;
}

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        std::cerr << "Usage: " << argv[0] << " <input_file>" << std::endl;
        return 1;
    }

    std::string inputPath = argv[1];

    // --- Generate output name automatically ---
    std::string outputPath;
    {
        // Find the number in the filename inputX.txt
        int num = -1;
        for (char c : inputPath)
        {
            if (isdigit(c))
            {
                if (num == -1)
                    num = c - '0';
                else
                    num = num * 10 + (c - '0');
            }
        }

        if (num == -1)
        {
            std::cerr << "Error: Input file name must contain a number like inputX.txt!" << std::endl;
            return 1;
        }

        outputPath = "output" + std::to_string(num) + ".txt";
    }

    // --- Host Side: Read Input ---
    std::ifstream inFile(inputPath);
    if (!inFile.is_open())
    {
        std::cerr << "Error: Could not open input file " << inputPath << std::endl;
        return 1;
    }

    int n1, m1, n2, m2;

    // Read Matrix A
    if (!(inFile >> n1 >> m1))
    {
        std::cerr << "Error reading dimensions A" << std::endl;
        return 1;
    }
    std::vector<int> h_A(n1 * m1);
    for (int i = 0; i < n1 * m1; ++i)
        inFile >> h_A[i];

    // Read Matrix B
    if (!(inFile >> n2 >> m2))
    {
        std::cerr << "Error reading dimensions B" << std::endl;
        return 1;
    }
    std::vector<int> h_B(n2 * m2);
    for (int i = 0; i < n2 * m2; ++i)
        inFile >> h_B[i];

    inFile.close();

    // --- Validation ---
    if (m1 != n2)
    {
        std::cerr << "Error: Incompatible matrix dimensions for multiplication: "
                  << "(" << n1 << "x" << m1 << ") and (" << n2 << "x" << m2 << ")" << std::endl;
        return 1;
    }
    int n3 = n1;
    int m3 = m2;
    std::vector<int> h_C(n3 * m3);

    /* **************** DO NOT CHANGE ANYTHING ABOVE IT   ****************************/

    int *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, n1 * m1 * sizeof(int));
    cudaMalloc(&d_B, n2 * m2 * sizeof(int));
    cudaMalloc(&d_C, n3 * m3 * sizeof(int));
    cudaMemcpy(d_A, h_A.data(), n1 * m1 * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), n2 * m2 * sizeof(int), cudaMemcpyHostToDevice);

    auto t_start = chrono::high_resolution_clock::now();

    /*
        All the kernel calls Only must be between these timestamp.
    */
    dim3 grid((n3 + TILE_SIZE - 1) / TILE_SIZE, (m3 + TILE_SIZE - 1) / TILE_SIZE);
    dim3 block(TILE_SIZE, TILE_SIZE);
    multiply<<<grid, block>>>(d_A, d_B, d_C, n1, m1, n2, m2);

    // Do not change anything above this line
    auto t_end = chrono::high_resolution_clock::now();
    chrono::duration<double> elapsed = t_end - t_start;

    cudaMemcpy(h_C.data(), d_C, n3 * m3 * sizeof(int), cudaMemcpyDeviceToHost);

    /* **************** DO NOT CHANGE ANYTHING BELOW IT   ****************************/
    // --- Write Output ---
    std::ofstream outFile(outputPath);
    if (!outFile.is_open())
    {
        std::cerr << "Error: Could not open output file " << outputPath << std::endl;
        return 1;
    }

    outFile << n3 << " " << m3 << "\n";
    for (int i = 0; i < n3; ++i)
    {
        for (int j = 0; j < m3; ++j)
        {
            outFile << h_C[i * m3 + j] << (j == m3 - 1 ? "" : " ");
        }
        outFile << "\n";
    }
    // Write time in seconds
    outFile << elapsed.count() << "\n";
    outFile.close();

    std::cout << "✔ Output written to " << outputPath << std::endl;

    return 0;
}
