#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>

struct Probe {
    std::uint64_t dedicated_bytes;
    std::int32_t compute_major;
    std::int32_t compute_minor;
    std::int32_t runtime_version;
    std::uint8_t uuid[16];
};

extern "C" int tachylite_cuda_properties(int ordinal, Probe* out) {
    if (ordinal < 0) {
        if (const auto error = cudaGetDevice(&ordinal); error != cudaSuccess) return error;
    }
    cudaDeviceProp device{};
    if (const auto error = cudaGetDeviceProperties(&device, ordinal); error != cudaSuccess)
        return error;
    int version = 0;
    if (const auto error = cudaRuntimeGetVersion(&version); error != cudaSuccess) return error;
    out->dedicated_bytes = device.totalGlobalMem;
    out->compute_major = device.major;
    out->compute_minor = device.minor;
    out->runtime_version = version;
    std::memcpy(out->uuid, device.uuid.bytes, sizeof(out->uuid));
    return cudaSuccess;
}

__global__ void increment(std::uint32_t* value) {
    *value += 1;
}

static cudaError_t round_trip(std::uint32_t input, std::uint32_t* output) {
    std::uint32_t* device = nullptr;
    auto error = cudaMalloc(&device, sizeof(input));
    if (error != cudaSuccess) return error;
    error = cudaMemcpy(device, &input, sizeof(input), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) {
        increment<<<1, 1>>>(device);
        error = cudaGetLastError();
    }
    if (error == cudaSuccess)
        error = cudaMemcpy(output, device, sizeof(input), cudaMemcpyDeviceToHost);
    const auto cleanup = cudaFree(device);
    return error == cudaSuccess ? cleanup : error;
}

extern "C" int tachylite_cuda_round_trip(int ordinal, std::uint32_t input, std::uint32_t* output) {
    int previous = 0;
    if (const auto error = cudaGetDevice(&previous); error != cudaSuccess) return error;
    if (ordinal < 0 || ordinal == previous) return round_trip(input, output);
    if (const auto error = cudaSetDevice(ordinal); error != cudaSuccess) return error;
    const auto result = round_trip(input, output);
    const auto restore = cudaSetDevice(previous);
    return result == cudaSuccess ? restore : result;
}
