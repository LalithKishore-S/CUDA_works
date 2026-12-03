#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/remove.h>

#define INF 2147483647 // simply INT_MAX
#define BLOCK_SIZE 1024 // you can change it.

struct IsStaleFar {
    int *d_queue_state;
    int *d_tent;
    int last_cutoff;

    __host__ __device__
    bool operator()(const int v) const {
        return d_queue_state[v] != 2 || d_tent[v] <= last_cutoff;
    }
};

__global__ void initialize_kernel(int *d_tent, int *d_queue_state, int * d_near, int *d_near_count, int *d_far_count, int *d_settled_count, int src, int N){
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ( blockIdx.x == 0 && threadIdx.x == 0){
        *d_far_count = 0;
        *d_settled_count = 0;
    }
    if (global_idx < N){
        d_tent[global_idx] = INF;
        d_queue_state[global_idx] = 0;
        if (global_idx == src){
            d_tent[global_idx] = 0;
            d_queue_state[global_idx] = 1;
            *d_near_count = 1;
            d_near[*d_near_count-1] = src; 
        }
    }
}

__global__ void prepare_near_kernel(
    int *d_near,
    int near_count,
    int *d_queue_state
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < near_count) {
        int u = d_near[idx];
        atomicExch(&d_queue_state[u], 0);
    }
}

__global__ void process_all_near_nodes(int *d_offsets, int *d_neighs, int *d_weights, int *d_tent, int *d_near, int *d_near_count, int *d_far, int *d_far_count, int *d_queue_state, int *d_settled, int *d_settled_count, int delta_mode, int N, int E, int *d_near_next, int *d_near_next_count, int cutoff, int *d_settled_flag){

    int global_near_node_idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long upperbound = cutoff;
    if (global_near_node_idx < *d_near_count){
        int node_idx = d_near[global_near_node_idx];

        if (atomicCAS(&d_settled_flag[node_idx], 0, 1) == 0)
        {
            int pos = atomicAdd(d_settled_count, 1);
            d_settled[pos] = node_idx;
        }

        int dist_u = d_tent[node_idx];

        if (dist_u == INF)
            return;

        for(int n_idx = d_offsets[node_idx]; n_idx < d_offsets[node_idx+1]; n_idx++){
            int neigh = d_neighs[n_idx];
            int weight = d_weights[n_idx];

            if (weight > delta_mode) continue;

            

            long long candidate = (long long)dist_u + weight;

            if (candidate >= INF)
                continue;
            int temp_dis = (int) candidate;

            int old_dist = atomicMin(&d_tent[neigh], temp_dis);

            if(temp_dis < old_dist){
                if (temp_dis <= upperbound){
                    int old_state = atomicCAS(&d_queue_state[neigh], 0, 1);
                    if (old_state == 2) old_state = atomicCAS(&d_queue_state[neigh], 2, 1);

                    if (old_state == 0 || old_state == 2){
                        int pos = atomicAdd(d_near_next_count, 1);
                        if (pos < N) d_near_next[pos] = neigh;
                    }
                }
                else{
                    int old_state = atomicCAS(&d_queue_state[neigh], 0, 2);
                    if (old_state == 0){
                        int pos = atomicAdd(d_far_count, 1);
                        if (pos < N) d_far[pos] = neigh;
                    }
                }
            }
        }
    }
}

__global__ void heavy_edge_kernel(int *d_offset, int *d_neighs, int *d_weights, int *d_tent, int *d_far, int *d_far_count, int *d_queue_state, int delta_mode, int N, int E, int Dmin, int * d_settled, int *d_settled_count){
    int global_idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (global_idx < *d_settled_count){
        int node_idx = d_settled[global_idx];
        int dis_u = d_tent[node_idx];
        
        long long upperbound = (long long) Dmin + delta_mode;

        if (dis_u >= INF) return;

        for (int n_idx = d_offset[node_idx]; n_idx < d_offset[node_idx+1]; n_idx++){
            int neigh = d_neighs[n_idx];
            int weight = d_weights[n_idx];

            if (weight <= delta_mode) continue;

            long long candidate = (long long)dis_u + weight;

            if (candidate >= INF)
                continue;
            int temp_dis = (int) candidate;

            int old_dis = atomicMin(&d_tent[neigh], temp_dis);

            if(temp_dis < old_dis){
                int old_state = atomicCAS(&d_queue_state[neigh], 0, 2);
                if (old_state == 0){
                    int pos = atomicAdd(d_far_count, 1);
                    if (pos < N) d_far[pos] = neigh;
                }
            }
        }
    }

}

__global__ void generate_far_keys_kernel(int *d_far, int *d_tent, int *d_far_keys, int far_count ) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < far_count) {
        int v = d_far[idx];
        d_far_keys[idx] = d_tent[v];
    }
}

__global__ void promote_far_kernel(int *d_far, int promote_count, int *d_near, int *d_near_count, int *d_queue_state, int N ) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < promote_count) {

        int v = d_far[idx];

        int old_state = atomicCAS( &d_queue_state[v], 2, 1);

        if (old_state == 2) {
            int pos = atomicAdd(d_near_count, 1);

            if (pos < N)
                d_near[pos] = v;
        }
    }
}

int promote_far_to_near(int *d_far, int *d_far_keys, int *d_far_count, int *d_tent, int *d_queue_state, int *d_near, int *d_near_count, int delta_mode, int K, int N, int &Dmin, int &active_delta, int &cutoff, int last_cutoff, std::ofstream &output_file) {
    int h_far_count;

    cudaMemcpy(&h_far_count, d_far_count, sizeof(int), cudaMemcpyDeviceToHost );

    if (h_far_count == 0)
        return 0;

    thrust::device_ptr<int> far_begin(d_far);

    auto far_end = thrust::remove_if( thrust::device, far_begin, far_begin + h_far_count,  IsStaleFar{d_queue_state, d_tent, last_cutoff});

    h_far_count = (int)(far_end - far_begin);

    cudaMemcpy(d_far_count, &h_far_count, sizeof(int), cudaMemcpyHostToDevice );

    if (h_far_count == 0)
        return 0;

    generate_far_keys_kernel<<<(h_far_count + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>( d_far, d_tent, d_far_keys, h_far_count );

    thrust::device_ptr<int> keys_begin(d_far_keys);

    thrust::sort_by_key( thrust::device, keys_begin, keys_begin + h_far_count, far_begin );
    cudaMemcpy(&Dmin, d_far_keys, sizeof(int), cudaMemcpyDeviceToHost);

    if (delta_mode == -1) {
        int target_idx = std::min(K - 1, h_far_count - 1);
        int target_distance;

        cudaMemcpy(&target_distance, d_far_keys + target_idx, sizeof(int), cudaMemcpyDeviceToHost);

        int raw_delta = target_distance - Dmin;
        output_file << raw_delta << "\n";

        active_delta = (raw_delta == 0) ? 1 : raw_delta;
        cutoff = target_distance;               // Dcutoff from section 11.2
    }
    else {
        active_delta = delta_mode;
        long long c = (long long)Dmin + delta_mode;
        cutoff = (c >= INF) ? INF - 1 : (int)c;
    }

    auto promote_end = thrust::upper_bound(thrust::device, keys_begin, keys_begin + h_far_count, cutoff);

    int promote_count = (int)(promote_end - keys_begin);

    if (promote_count == 0)
        return 0;

    cudaMemset(d_near_count, 0, sizeof(int));

    promote_far_kernel<<< (promote_count + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE >>>( d_far, promote_count, d_near, d_near_count, d_queue_state, N );

    far_end = thrust::remove_if( thrust::device, far_begin, far_begin + h_far_count, IsStaleFar{d_queue_state, d_tent, last_cutoff});

    h_far_count = (int)(far_end - far_begin);

    cudaMemcpy( d_far_count, &h_far_count, sizeof(int), cudaMemcpyHostToDevice);

    return promote_count;
}


void run_delta_stepping_single_source(
    int *d_offsets,
    int *d_neighs,
    int *d_weights,
    int *d_tent,
    int *d_queue_state,
    int *d_far,
    int *d_near,
    int *d_near_next,
    int *d_near_next_count,
    int *d_far_count,
    int *d_near_count,
    int *d_settled,
    int *d_settled_count,
    int *d_settled_flag,
    int *d_far_keys,
    int src,
    int delta_mode,
    int K,
    int N,
    int E,
    std::ofstream &output_file
)
{
    initialize_kernel<<<(N+BLOCK_SIZE-1)/BLOCK_SIZE, BLOCK_SIZE>>>(d_tent, d_queue_state, d_near, d_near_count, d_far_count, d_settled_count, src, N);

    int h_near_count = 1;
    int h_far_count = 0;
    int Dmin = 0;
    int active_delta = (delta_mode == -1) ? 0: delta_mode;
    int cutoff = active_delta;
    int last_cutoff = -1;

    cudaMemset(d_settled_flag, 0, N * sizeof(int));

    while(!(h_near_count == 0 && h_far_count == 0)){

        cudaMemset(d_settled_count, 0, sizeof(int));
        cudaMemset(d_settled_flag, 0, N * sizeof(int));

        while(!(h_near_count == 0)){
            
            prepare_near_kernel<<<(h_near_count + BLOCK_SIZE - 1) / BLOCK_SIZE,BLOCK_SIZE>>>(d_near, h_near_count, d_queue_state);

            cudaMemset(d_near_next_count, 0, sizeof(int));
            process_all_near_nodes<<<(h_near_count+1023)/1024, 1024>>>(d_offsets, d_neighs, d_weights, d_tent,d_near, d_near_count, d_far, d_far_count, d_queue_state, d_settled, d_settled_count, active_delta, N, E, d_near_next, d_near_next_count, cutoff, d_settled_flag); 

            std::swap(d_near, d_near_next);
            std::swap(d_near_count, d_near_next_count);

            cudaMemcpy(&h_near_count, d_near_count, sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(&h_far_count, d_far_count, sizeof(int), cudaMemcpyDeviceToHost);
        }

        //heavy edge processing
        int h_settled_count;
        cudaMemcpy(&h_settled_count, d_settled_count, sizeof(int), cudaMemcpyDeviceToHost);
        if (h_settled_count > 0) heavy_edge_kernel<<<(h_settled_count+1023)/1024, 1024>>>(d_offsets, d_neighs, d_weights, d_tent, d_far, d_far_count, d_queue_state, active_delta, N, E, Dmin, d_settled, d_settled_count);

        promote_far_to_near(d_far, d_far_keys, d_far_count, d_tent, d_queue_state, d_near, d_near_count, delta_mode, K, N, Dmin, active_delta, cutoff, last_cutoff, output_file );
        last_cutoff = cutoff;
        cudaMemcpy(&h_near_count, d_near_count, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_far_count, d_far_count, sizeof(int), cudaMemcpyDeviceToHost);
    }

}

// ============================================================================
// MAIN FUNCTION
// ============================================================================

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        std::cerr << "Usage: " << argv[0] << " <input_file> <output_file>\n";
        return 1;
    }

    std::ifstream infile(argv[1]);
    if (!infile.is_open())
    {
        std::cerr << "Error: Unable to open input file " << argv[1] << "\n";
        return 1;
    }

    std::ofstream outfile(argv[2]);
    if (!outfile.is_open())
    {
        std::cerr << "Error: Unable to open output file " << argv[2] << "\n";
        return 1;
    }

    int delta_mode, K, N, E, S_count;
    infile >> delta_mode >> K;
    infile >> N >> E >> S_count;

    std::vector<int> sources(S_count);
    for (int i = 0; i < S_count; ++i)
    {
        infile >> sources[i];
    }

    int *offsets = new int[ N + 1 ] { 0 };
    for (int i = 0; i <= N; ++i)
    {
        infile >> offsets[i];
    }

    int *neighs = new int[ E ] { 0 };
    for (int i = 0; i < E; ++i)
    {
        infile >> neighs[i];
    }

    int *weights = new int[ E ] { 0 };
    for (int i = 0; i < E; ++i)
    {
        infile >> weights[i];
    }

    infile.close();

    int *d_offsets = nullptr, *d_neighs = nullptr, *d_weights = nullptr;
    cudaMalloc(&d_offsets, (N + 1) * sizeof(int));
    cudaMalloc(&d_neighs, E * sizeof(int));
    cudaMalloc(&d_weights, E * sizeof(int));

    cudaMemcpy(d_offsets, offsets, (N + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_neighs, neighs, E * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_weights, weights, E * sizeof(int), cudaMemcpyHostToDevice);

    int *h_tent = new int[ N ] { 0 }; // sssp distance arry. tent means tentative distance
    int *d_tent;
    cudaMalloc(&d_tent, N * sizeof(int));

    int *d_queue_state;
    cudaMalloc(&d_queue_state, N*sizeof(int));
    
    int *d_near, *d_far;
    int *d_near_count, *d_far_count, *d_settled, *d_settled_count;

    int *d_near_next;
    int *d_near_next_count;
    int *d_settled_flag;
    int *d_far_keys;

    cudaMalloc(&d_far_keys, N * sizeof(int));
    cudaMalloc(&d_near_next, N * sizeof(int));
    cudaMalloc(&d_near_next_count, sizeof(int));
    cudaMalloc(&d_settled_flag, N * sizeof(int));

    cudaMalloc(&d_near, N*sizeof(int));
    cudaMalloc(&d_far, N*sizeof(int));
    cudaMalloc(&d_near_count, 1*sizeof(int));
    cudaMalloc(&d_far_count, 1*sizeof(int));
    cudaMalloc(&d_settled, N*sizeof(int));
    cudaMalloc(&d_settled_count, 1*sizeof(int));    



    for (int i = 0; i < S_count; ++i)
    {
        int source = sources[i];

        outfile << source << "\n";

        run_delta_stepping_single_source(
            d_offsets,
            d_neighs,
            d_weights,
            d_tent,
            d_queue_state,
            d_far,
            d_near,
            d_near_next,
            d_near_next_count,
            d_far_count,
            d_near_count,
            d_settled,
            d_settled_count,
            d_settled_flag,
            d_far_keys,
            source,
            delta_mode,
            K,
            N,
            E,
            outfile
        );

        cudaMemcpy(h_tent, d_tent, N * sizeof(int), cudaMemcpyDeviceToHost);

        for (int v = 0; v < N; ++v)
        {
            outfile << h_tent[v] << "\n";
        }
    }

    delete[] offsets;
    delete[] neighs;
    delete[] weights;

    outfile.close();
    return 0;
}