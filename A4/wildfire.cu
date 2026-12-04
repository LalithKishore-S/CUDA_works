// Your solution. This is the only file you submit.
// It is compiled together with the provided harness.cu:
//     nvcc -arch=sm_70 harness.cu wildfire.cu -o main
// See wildfire.h for the definitions you can use and the full contract of
// run_simulation().
#include "wildfire.h"
#include <climits>
#include <cstdlib>
#include <algorithm>

#define BLOCK_SIZE 256 // you can change it.

// ============================================================================
// CUDA KERNELS
// ============================================================================

// __global__ void initialize_fires_kernel(
//     uint8_t *d_state,
//     const int *d_fires,
//     int F,
//     int N)
// {
//     int idx = blockIdx.x * blockDim.x + threadIdx.x;

//     if (idx < F)
//     {
//         int row = d_fires[2 * idx];
//         int col = d_fires[2 * idx + 1];

//         int cell_idx = row * N + col;

//         d_state[cell_idx] = BURNING;
//     }
// }

__global__ void initialize_fires_kernel(
    uint8_t *d_state,
    int *d_worklist,
    const int *d_fires,
    int F,
    int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < F)
    {
        int row = d_fires[2 * idx];
        int col = d_fires[2 * idx + 1];

        int cell_idx = row * N + col;

        d_state[cell_idx] = BURNING;
        d_worklist[idx] = cell_idx;
    }
}

__global__ void initialize_station_mask(
    uint8_t *d_station_mask,
    const int *d_stations,
    int K,
    int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < K)
    {
        int row = d_stations[2 * idx];
        int col = d_stations[2 * idx + 1];

        int cell_idx = row * N + col;

        d_station_mask[cell_idx] = 1;
    }
}

__device__ int compute_heat(
    Params p,
    const uint8_t *d_state,
    const uint8_t *d_elev,
    int row,
    int col)
{
    int heat = 0;
    for (int x = -2; x <= 2; x++){
        for (int y = -2; y <= 2; y++){
            int neighbor_row = row + x;
            int neighbor_col = col + y;

            if (!(neighbor_row >= 0 && neighbor_row < p.N && neighbor_col >= 0 && neighbor_col < p.N) || (neighbor_row == row && neighbor_col == col) || d_state[neighbor_row * p.N + neighbor_col] != BURNING) continue;
            int a = p.H;
            int b = 1;

            int d_t_x = row - neighbor_row;
            int d_t_y = col - neighbor_col;
            if ((d_t_x == p.dr && d_t_y == p.dc) || (d_t_x == 2 * p.dr && d_t_y == 2 * p.dc)) a *= p.W;
            else if ((d_t_x == -p.dr && d_t_y == -p.dc) || (d_t_x == -2 * p.dr && d_t_y == -2 * p.dc)) b *= p.W;

            int elev_diff = d_elev[row * p.N + col] - d_elev[neighbor_row * p.N + neighbor_col];
            if (elev_diff > p.D) a *= p.S;
            else if (elev_diff < -p.D) b *= p.S;
            heat += a/b;
        }
    }
    return heat;
}

// __global__ void fire_spread_kernel(
//     Params p,
//     uint8_t *d_state,
//     uint8_t *d_fuel,
//     uint8_t *d_elev,
//     uint8_t *d_state_fire,
//     uint8_t *d_fuel_fire,
//     uint8_t *d_station_mask)
// {
//     int global_idx = blockIdx.x * blockDim.x + threadIdx.x;

//     if (global_idx < p.N * p.N && d_station_mask[global_idx] == 0)
//     {
//         int row = global_idx / p.N;
//         int col = global_idx % p.N;

//         if (d_state[global_idx] == BURNT || d_state[global_idx] == WET)
//         {
//             return;
//         }
//         else if (d_state[global_idx] == BURNING)
//         {
//             d_fuel_fire[global_idx] -= 1;
//             if (d_fuel_fire[global_idx] == 0)
//             {
//                 d_state_fire[global_idx] = BURNT;
//             }
//         }
//         else if (d_state[global_idx] == UNBURNT){
//             int heat = 0;
//             for (int x = -2; x <= 2; x++){
//                 for (int y = -2; y <= 2; y++){
//                     int neighbor_row = row + x;
//                     int neighbor_col = col + y;

//                     if (!(neighbor_row >= 0 && neighbor_row < p.N && neighbor_col >= 0 && neighbor_col < p.N) || (neighbor_row == row && neighbor_col == col) || d_state[neighbor_row * p.N + neighbor_col] != BURNING) continue;
//                     int a = p.H;
//                     int b = 1;

//                     int d_t_x = row - neighbor_row;
//                     int d_t_y = col - neighbor_col;
//                     if ((d_t_x == p.dr && d_t_y == p.dc) || (d_t_x == 2 * p.dr && d_t_y == 2 * p.dc)) a *= p.W;
//                     else if ((d_t_x == -p.dr && d_t_y == -p.dc) || (d_t_x == -2 * p.dr && d_t_y == -2 * p.dc)) b *= p.W;

//                     int elev_diff = d_elev[row * p.N + col] - d_elev[neighbor_row * p.N + neighbor_col];
//                     if (elev_diff > p.D) a *= p.S;
//                     else if (elev_diff < -p.D) b *= p.S;
//                     heat += a/b;
//                 }
//             }
//             if (heat >= p.I && d_fuel[global_idx] > 0){
//                 d_state_fire[global_idx] = BURNING;
//             }
//         }

//     }
// }

__global__ void fire_spread_kernel(
    Params p,
    const int *d_worklist,
    int num_burning,
    const uint8_t *d_state,
    uint8_t *d_fuel,
    const uint8_t *d_elev,
    const uint8_t *d_station_mask,
    int *d_stamp,
    int stamp,
    int *d_next_worklist,
    int *d_count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_burning)
    {
        int global_idx = d_worklist[idx];
        int row = global_idx / p.N;
        int col = global_idx % p.N;

        d_fuel[global_idx] -= 1;

        for (int x = -2; x <= 2; x++){
            for (int y = -2; y <= 2; y++){
                int neighbor_row = row + x;
                int neighbor_col = col + y;

                if (!(neighbor_row >= 0 && neighbor_row < p.N && neighbor_col >= 0 && neighbor_col < p.N) || (x == 0 && y == 0)) continue;

                int neighbor_idx = neighbor_row * p.N + neighbor_col;
                if (d_state[neighbor_idx] != UNBURNT || d_fuel[neighbor_idx] == 0 || d_station_mask[neighbor_idx]) continue;
                if (atomicExch(&d_stamp[neighbor_idx], stamp) == stamp) continue;

                int heat = compute_heat(p, d_state, d_elev, neighbor_row, neighbor_col);
                if (heat >= p.I){
                    int pos = atomicAdd(&d_count[0], 1);
                    d_next_worklist[pos] = neighbor_idx;
                }
            }
        }
    }
}


__global__ void crew_kernel(
    Params p,
    const uint8_t *d_state,
    const uint8_t *d_station_mask,
    int *d_crews,
    int *d_extinguish
)
{
    int crew_id = blockIdx.x;
    int tid = threadIdx.x;

    int cells = p.N * p.N;

    __shared__ int s_best_dist[BLOCK_SIZE];
    __shared__ int s_best_idx[BLOCK_SIZE];

    int cr = d_crews[3 * crew_id];
    int cc = d_crews[3 * crew_id + 1];
    int water = d_crews[3 * crew_id + 2];

    int local_best_dist = INT_MAX;
    int local_best_idx = -1;

    bool search_fire = (water > 0);

    for (int idx = tid; idx < cells; idx += blockDim.x)
    {
        bool valid_target;

        if (search_fire)
            valid_target = (d_state[idx] == BURNING);
        else
            valid_target = (d_station_mask[idx] != 0);

        if (!valid_target)
            continue;

        int row = idx / p.N;
        int col = idx % p.N;

        int dr = abs(row - cr);
        int dc = abs(col - cc);
        int dist = (max(dr, dc) + p.R - 1) / p.R;

        if (dist < local_best_dist ||
            (dist == local_best_dist &&
             (local_best_idx == -1 || idx < local_best_idx)))
        {
            local_best_dist = dist;
            local_best_idx = idx;
        }
    }

    s_best_dist[tid] = local_best_dist;
    s_best_idx[tid] = local_best_idx;

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            int other_dist = s_best_dist[tid + stride];
            int other_idx = s_best_idx[tid + stride];

            if (other_dist < s_best_dist[tid] ||
                (other_dist == s_best_dist[tid] &&
                 other_idx != -1 &&
                 (s_best_idx[tid] == -1 ||
                  other_idx < s_best_idx[tid])))
            {
                s_best_dist[tid] = other_dist;
                s_best_idx[tid] = other_idx;
            }
        }
        __syncthreads();
    }

    // Thread 0 has the closest target.
    if (tid == 0)
    {
        int target_idx = s_best_idx[0];
        if (target_idx != -1)
        {
            int tr = target_idx / p.N;
            int tc = target_idx % p.N;

            int dr = tr - cr;
            int dc = tc - cc;

            // Limit movement independently in each dimension.
            if (dr > p.R) dr = p.R;
            if (dr < -p.R) dr = -p.R;

            if (dc > p.R) dc = p.R;
            if (dc < -p.R) dc = -p.R;

            cr += dr;
            cc += dc;
        }

        int destination = cr * p.N + cc;

        if (water > 0 && d_state[destination] == BURNING)
        {
            atomicExch(&d_extinguish[destination], 1);
            water--;
        }

        if (d_station_mask[destination])
        {
            water = p.X;
        }

        d_crews[3 * crew_id] = cr;
        d_crews[3 * crew_id + 1] = cc;
        d_crews[3 * crew_id + 2] = water;
    }
}


// __global__ void merge_kernel(
//     int cells,
//     uint8_t *d_state_fire,
//     const int *d_extinguish
// )
// {
//     int idx = blockIdx.x * blockDim.x + threadIdx.x;

//     if (idx >= cells)
//         return;

//     if (d_extinguish[idx])
//     {
//         d_state_fire[idx] = WET;
//     }
// }

__global__ void fire_commit_kernel(
    const int *d_worklist,
    int num_burning,
    int *d_next_worklist,
    int *d_count,
    uint8_t *d_state,
    const uint8_t *d_fuel,
    int *d_extinguish)
{
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int num_ignited = d_count[0];

    for (int idx = global_idx; idx < num_burning; idx += stride)
    {
        int cell_idx = d_worklist[idx];

        if (d_extinguish[cell_idx])
        {
            d_extinguish[cell_idx] = 0;
            d_state[cell_idx] = WET;
        }
        else if (d_fuel[cell_idx] == 0)
        {
            d_state[cell_idx] = BURNT;
        }
        else
        {
            int pos = num_ignited + atomicAdd(&d_count[1], 1);
            d_next_worklist[pos] = cell_idx;
        }
    }

    for (int idx = global_idx; idx < num_ignited; idx += stride)
    {
        d_state[d_next_worklist[idx]] = BURNING;
    }
}



// ============================================================================
// SIMULATION DRIVER
// ============================================================================

void run_simulation(Params p, uint8_t *state, uint8_t *fuel, const uint8_t *elev,
                    int F, const int *fires, int K, const int *stations,
                    int C, int *crews)
{
    uint8_t *d_state, *d_fuel, *d_elev;
    int *d_fires, *d_stations, *d_crews;

    // uint8_t *d_state_fire, *d_fuel_fire;
    int *d_stamp, *d_worklist, *d_next_worklist, *d_count;
    int *d_extinguish;

    d_fires = nullptr;
    d_stations = nullptr;
    d_crews = nullptr;

    if (F > 0) {
        cudaMalloc(&d_fires, 2ULL * F * sizeof(int));
        cudaMemcpy(d_fires, fires, 2ULL * F * sizeof(int),
                cudaMemcpyHostToDevice);
    }

    if (K > 0) {
        cudaMalloc(&d_stations, 2ULL * K * sizeof(int));
        cudaMemcpy(d_stations, stations, 2ULL * K * sizeof(int),
                cudaMemcpyHostToDevice);
    }

    if (C > 0) {
        cudaMalloc(&d_crews, 3ULL * C * sizeof(int));
        cudaMemcpy(d_crews, crews, 3ULL * C * sizeof(int),
                cudaMemcpyHostToDevice);
    }

    cudaMalloc(&d_state, p.N * p.N * sizeof(uint8_t));
    cudaMalloc(&d_fuel, p.N * p.N * sizeof(uint8_t));
    cudaMalloc(&d_elev, p.N * p.N * sizeof(uint8_t));
    // cudaMalloc(&d_fuel_fire, p.N * p.N * sizeof(uint8_t));
    // cudaMalloc(&d_state_fire, p.N * p.N * sizeof(uint8_t));
    cudaMalloc(&d_extinguish, p.N * p.N * sizeof(int));
    cudaMalloc(&d_stamp, p.N * p.N * sizeof(int));
    cudaMalloc(&d_worklist, p.N * p.N * sizeof(int));
    cudaMalloc(&d_next_worklist, p.N * p.N * sizeof(int));
    cudaMalloc(&d_count, 2 * sizeof(int));

    cudaMemcpy(d_state, state, p.N * p.N * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_fuel, fuel, p.N * p.N * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_elev, elev, p.N * p.N * sizeof(uint8_t), cudaMemcpyHostToDevice);
    // cudaMemcpy(d_state_fire, state, p.N * p.N * sizeof(uint8_t), cudaMemcpyHostToDevice);
    // cudaMemcpy(d_fuel_fire, fuel, p.N * p.N * sizeof(uint8_t), cudaMemcpyHostToDevice);

    cudaMemset(d_extinguish, 0, p.N * p.N * sizeof(int));
    cudaMemset(d_stamp, 0, p.N * p.N * sizeof(int));
    cudaMemset(d_count, 0, 2 * sizeof(int));

    if (F>0) {
        // initialize_fires_kernel<<<(F + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_state, d_fires, F, p.N);
        initialize_fires_kernel<<<(F + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_state, d_worklist, d_fires, F, p.N);
    }
    uint8_t *d_station_mask;
    cudaMalloc(&d_station_mask, p.N * p.N * sizeof(uint8_t));
    cudaMemset(d_station_mask, 0, p.N * p.N * sizeof(uint8_t));
    if (K>0) {
        initialize_station_mask<<<(K + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(d_station_mask, d_stations, K, p.N);
    }

    // if(F>0 || C>0) {
    //     for (int t = 0; t < p.T; t++){
    //         cudaMemcpyAsync(d_state_fire, d_state, p.N * p.N, cudaMemcpyDeviceToDevice);
    //         cudaMemcpyAsync(d_fuel_fire,  d_fuel,  p.N * p.N, cudaMemcpyDeviceToDevice);
    //         fire_spread_kernel<<<(p.N * p.N + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(p, d_state, d_fuel, d_elev, d_state_fire, d_fuel_fire, d_station_mask);

    //         if (C>0){
    //             crew_kernel<<<C, BLOCK_SIZE>>>(p, d_state, d_station_mask, d_crews, d_extinguish);
    //         }

    //         merge_kernel<<<(p.N * p.N + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(p.N * p.N, d_state_fire, d_extinguish );
    //         std::swap(d_state, d_state_fire);
    //         std::swap(d_fuel, d_fuel_fire);
    //     }
    // }
    int num_burning = F;

    if(F>0 || C>0) {
        for (int t = 0; t < p.T; t++){
            if (num_burning == 0 && C == 0) break;

            int fire_blocks = (num_burning + BLOCK_SIZE - 1) / BLOCK_SIZE;

            if (num_burning > 0){
                cudaMemset(d_count, 0, 2 * sizeof(int));
                fire_spread_kernel<<<fire_blocks, BLOCK_SIZE>>>(p, d_worklist, num_burning, d_state, d_fuel, d_elev, d_station_mask, d_stamp, t + 1, d_next_worklist, d_count);
            }

            if (C>0){
                crew_kernel<<<C, BLOCK_SIZE>>>(p, d_state, d_station_mask, d_crews, d_extinguish);
            }

            if (num_burning > 0){
                fire_commit_kernel<<<fire_blocks, BLOCK_SIZE>>>(d_worklist, num_burning, d_next_worklist, d_count, d_state, d_fuel, d_extinguish);

                int h_count[2];
                cudaMemcpy(h_count, d_count, 2 * sizeof(int), cudaMemcpyDeviceToHost);
                num_burning = h_count[0] + h_count[1];

                std::swap(d_worklist, d_next_worklist);
            }
        }
    }
    cudaMemcpy(state, d_state,
            p.N * p.N * sizeof(uint8_t),
            cudaMemcpyDeviceToHost);

    cudaMemcpy(fuel, d_fuel,
            p.N * p.N * sizeof(uint8_t),
            cudaMemcpyDeviceToHost);

    if (C > 0)
    {
        cudaMemcpy(crews, d_crews,
                3ULL * C * sizeof(int),
                cudaMemcpyDeviceToHost);
    }

    cudaFree(d_state);
    cudaFree(d_fuel);
    cudaFree(d_elev);

    // cudaFree(d_state_fire);
    // cudaFree(d_fuel_fire);

    cudaFree(d_extinguish);
    cudaFree(d_station_mask);

    if (F > 0) cudaFree(d_fires);
    if (K > 0) cudaFree(d_stations);
    if (C > 0) cudaFree(d_crews);
}                       