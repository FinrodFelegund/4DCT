#include <cuda.h>
#include <cuda_runtime.h>

#include "bilateral.h"
#include "../utils/embedding_utils.cuh"
#include "../utils/cuda_error_check.h"
#include "../utils/meta_macros.h"

__constant__ int cBatchStrideBack;
__constant__ int cColorStrideBack;

__constant__ int cSizesBack[4];
__constant__ int cStridesBack[4];

__constant__ int cKernelSizesBack[4];
__constant__ int cHalfWindowSizesBack[4];

__constant__ int cPadTBack;

template <typename scalar_t, int H, int L, int ACT>
__global__ void BilateralFilterCudaKernelEmbeddingBackward(const scalar_t* __restrict__ gradientInputTensor,
                                                           const scalar_t* __restrict__ inputTensor,
                                                           const scalar_t* __restrict__ outputTensor,
                                                           const scalar_t* __restrict__ outputWeightsTensor,
                                                           const scalar_t* __restrict__ kernel,
                                                           const scalar_t* __restrict__ embedding,
                                                           const int nParamsKernel,
                                                           const int nParamsEmbedding,
                                                           const bool computeInputGradient,
                                                           scalar_t* gradientOutputTensor,
                                                           scalar_t* gradientKernel,
                                                           scalar_t* gradientEmbedding){
    extern __shared__ unsigned char smemRaw[];
    scalar_t* sParams = reinterpret_cast<scalar_t*>(smemRaw);
    scalar_t* sParamsKernel = sParams, *sGradientsKernel = sParams + nParamsKernel;
    scalar_t* sParamsEmbedding = sParams + 2 * nParamsKernel, *sGradientsEmbedding = sParams + 2 * nParamsKernel + nParamsEmbedding;

    for(int i = threadIdx.x; i < nParamsKernel; i+=blockDim.x){
        sParamsKernel[i] = kernel[i];
        sGradientsKernel[i] = (scalar_t)0;
    }

    for(int i = threadIdx.x; i < nParamsEmbedding; i+=blockDim.x){
        sParamsEmbedding[i] = embedding[i];
        sGradientsEmbedding[i] = (scalar_t)0;
    }

    __syncthreads();

    const int homeOffset = blockIdx.x * blockDim.x + threadIdx.x;
    const int batchOffset = blockIdx.y * cBatchStrideBack;

    const bool active = homeOffset < cColorStrideBack;
    const int homeOffsetSafe = active ? homeOffset : 0;
    const int home = homeOffsetSafe + batchOffset;

    const int homeT = homeOffsetSafe / cStridesBack[0];
    const int homeX = (homeOffsetSafe - homeT * cStridesBack[0]) / cStridesBack[1];
    const int homeY = (homeOffsetSafe - homeT * cStridesBack[0] - homeX * cStridesBack[1]) / cStridesBack[2];
    const int homeZ = (homeOffsetSafe - homeT * cStridesBack[0] - homeX * cStridesBack[1] - homeY * cStridesBack[2]) / cStridesBack[3];

    const bool homePadded = homeT < cPadTBack || homeT >= (cSizesBack[0] - cPadTBack);

    const Embedding<scalar_t, H, L, ACT> network(sParamsEmbedding);
    const scalar_t homeValue = inputTensor[home];
    const scalar_t W_k = outputWeightsTensor[home];
    const scalar_t O_k = outputTensor[home];
    const scalar_t g_k = gradientInputTensor[home];

    const bool contributes = active && !homePadded && g_k != (scalar_t)0;

    const int halfT = cHalfWindowSizesBack[0], halfX = cHalfWindowSizesBack[1];
    const int halfY = cHalfWindowSizesBack[2], halfZ = cHalfWindowSizesBack[3];
    int kernelOffsets[4];
    kernelOffsets[0] = cKernelSizesBack[1] * cKernelSizesBack[2] * cKernelSizesBack[3];
    kernelOffsets[1] = cKernelSizesBack[2] * cKernelSizesBack[3];
    kernelOffsets[2] = cKernelSizesBack[3];
    kernelOffsets[3] = 1;

    scalar_t valueSum = 0;
    scalar_t homePart[H] = { (scalar_t)0 };
    embeddingHome<scalar_t, H, L, ACT>(network, homeValue, homePart);

    if(__any_sync(0xffffffff, contributes)){

        for(int kernelT = 0; kernelT < cKernelSizesBack[0]; kernelT++){
            const int neighbourT = homeT + kernelT - halfT;
            const bool validT = contributes && neighbourT >= 0 && neighbourT < cSizesBack[0];
            if(!__any_sync(0xffffffff, validT)){
                continue;
            }

            const int clampedT = min(max(neighbourT, 0), cSizesBack[0] - 1);

            for(int kernelX = 0; kernelX < cKernelSizesBack[1]; kernelX++){
                const int neighbourX = homeX + kernelX - halfX;
                const bool validX = validT && neighbourX >= 0 && neighbourX < cSizesBack[1];
                if(!__any_sync(0xffffffff, validX)){
                    continue;
                }

                const int clampedX = min(max(neighbourX, 0), cSizesBack[1] - 1);

                for(int kernelY = 0; kernelY < cKernelSizesBack[2]; kernelY++){
                    const int neighbourY = homeY + kernelY - halfY;
                    const bool validY = validX && neighbourY >= 0 && neighbourY < cSizesBack[2];
                    if(!__any_sync(0xffffffff, validY)){
                        continue;
                    }

                    const int clampedY = min(max(neighbourY, 0), cSizesBack[2] - 1);

                    for(int kernelZ = 0; kernelZ < cKernelSizesBack[3]; kernelZ++){
                        const int neighbourZ = homeZ + kernelZ - halfZ;
                        const bool valid = validY && neighbourZ >= 0 && neighbourZ < cSizesBack[3];
                        if(!__any_sync(0xffffffff, valid)){
                            continue;
                        }

                        const int clampedZ = min(max(neighbourZ, 0), cSizesBack[3] - 1);

                        const int neighbourOffset = batchOffset + clampedT * cStridesBack[0] + clampedX * cStridesBack[1] + clampedY * cStridesBack[2] + clampedZ;
                        const scalar_t neighbourValue = inputTensor[neighbourOffset];

                        const int kernelOffset = kernelT * kernelOffsets[0] + kernelX * kernelOffsets[1] + kernelY * kernelOffsets[2] + kernelZ;

                        scalar_t layerRegister[L + 1][H] = { (scalar_t)0 };
                        scalar_t colorWeight = embeddingForwardRegistered<scalar_t, H, L, ACT>(network, homePart, homeValue, neighbourValue, layerRegister);
                        scalar_t spatialWeight = sParamsKernel[kernelOffset];
                        scalar_t totalWeight = colorWeight * spatialWeight;

                        //dL/dKernel
                        scalar_t dKernel = valid ? (1 / W_k) * (colorWeight * (-O_k + neighbourValue)) * g_k : (scalar_t)0;
                        warpAccumulate(&sGradientsKernel[kernelOffset], dKernel);

                        //dL/dEmbedding
                        scalar_t dcolorWeight = valid ? (1 / W_k * (-O_k) * spatialWeight + 1 / W_k * neighbourValue * spatialWeight) * g_k : (scalar_t)0;
                        scalar_t embeddingInputGradient[2] = { (scalar_t)0 };
                        embeddingBackward<scalar_t, H, L, ACT>(network, homeValue, neighbourValue, embeddingInputGradient, dcolorWeight, colorWeight, layerRegister, sGradientsEmbedding);

                        //dL/dX
                        if(valid && computeInputGradient){
                            //dL/dX if m = k
                            valueSum += embeddingInputGradient[0];
                            //dL/dX if m != k
                            atomicAdd(&gradientOutputTensor[neighbourOffset], embeddingInputGradient[1] + totalWeight * g_k * 1 / W_k);
                        }
                    }
                }
            }
        }
    }

    if(contributes && computeInputGradient){
        atomicAdd(&gradientOutputTensor[home], valueSum);
    }

    __syncthreads();
    for(int i = threadIdx.x; i < nParamsKernel; i += blockDim.x){
        const scalar_t v = sGradientsKernel[i];
        if(v != (scalar_t)0){
            atomicAdd(&gradientKernel[i], v);
        }
    }

    __syncthreads();
    for(int i = threadIdx.x; i < nParamsEmbedding; i += blockDim.x){
        const scalar_t v = sGradientsEmbedding[i];
        if(v != (scalar_t)0){
            atomicAdd(&gradientEmbedding[i], v);
        }
    }
}


template <int C, int D>
void BilateralFilterCudaBackwardFunction(torch::Tensor gradientInputTensor,
                                         torch::Tensor inputTensor,
                                         torch::Tensor outputTensor,
                                         torch::Tensor outputWeightsTensor,
                                         torch::Tensor kernel,
                                         torch::Tensor embedding,
                                         int hiddenWidth,
                                         int hiddenLayers,
                                         int pad_t,
                                         int act,
                                         bool computeInputGradient,
                                         torch::Tensor gradientOutputTensor,
                                         torch::Tensor gradientKernel,
                                         torch::Tensor gradientEmbedding){

    TensorDescription desc = TensorDescription(inputTensor);

    int kernelSizes[4];
    int halfWindowSizes[4];
    for(int i = 0; i < 4; i++){
        kernelSizes[i] = kernel.size(i);
        halfWindowSizes[i] = kernel.size(i) / 2;
    }

    cudaMemcpyToSymbol(cBatchStrideBack, &desc.batchStride, sizeof(int));
    cudaMemcpyToSymbol(cColorStrideBack, &desc.channelStride, sizeof(int));
    cudaMemcpyToSymbol(cSizesBack, desc.sizes, sizeof(int) * 4);
    cudaMemcpyToSymbol(cStridesBack, desc.strides, sizeof(int) * 4);
    cudaMemcpyToSymbol(cKernelSizesBack, kernelSizes, sizeof(int) * 4);
    cudaMemcpyToSymbol(cHalfWindowSizesBack, halfWindowSizes, sizeof(int) * 4);
    cudaMemcpyToSymbol(cPadTBack, &pad_t, sizeof(int));

    cuda_error_check("Cuda check before kernel call");

    const int blockSize = 128;
    const dim3 grid(int(desc.channelStride + blockSize - 1) / blockSize, desc.batchCount);
    const int nParamsKernel = kernel.numel();
    const int nParamsEmbedding = embedding.numel();

#define LAUNCH(HW, HL, ACT)                                                                             \
    case (HW) * 100 + (HL) * 10 + ACT:                                                                  \
        BilateralFilterCudaKernelEmbeddingBackward<scalar_t, HW, HL, ACT><<<grid, blockSize, smem>>>(   \
            gradientInputTensor.data_ptr<scalar_t>(),                                                   \
            inputTensor.data_ptr<scalar_t>(),                                                           \
            outputTensor.data_ptr<scalar_t>(),                                                          \
            outputWeightsTensor.data_ptr<scalar_t>(),                                                   \
            kernel.data_ptr<scalar_t>(),                                                                \
            embedding.data_ptr<scalar_t>(),                                                             \
            nParamsKernel,                                                                              \
            nParamsEmbedding,                                                                           \
            computeInputGradient,                                                                       \
            gradientOutputTensor.data_ptr<scalar_t>(),                                                  \
            gradientKernel.data_ptr<scalar_t>(),                                                        \
            gradientEmbedding.data_ptr<scalar_t>());                                                    \
        break;


    AT_DISPATCH_FLOATING_TYPES(
        inputTensor.scalar_type(), "BilateralFilterCudaKernelEmbeddingBackward", ([&] {
            const size_t smem = (size_t)2 * (nParamsKernel + nParamsEmbedding) * sizeof(scalar_t);
            TORCH_CHECK(smem <= 49152, "kernel and network too large for shared memory (", smem, " bytes)");

            switch(hiddenWidth * 100 + hiddenLayers * 10 + act){
                LAUNCH(8, 0, 0) LAUNCH(8, 1, 0) LAUNCH(8, 2, 0) LAUNCH(8, 3, 0)
                LAUNCH(16, 0, 0) LAUNCH(16, 1, 0) LAUNCH(16, 2, 0) LAUNCH(16, 3, 0)

                LAUNCH(8, 0, 1) LAUNCH(8, 1, 1) LAUNCH(8, 2, 1) LAUNCH(8, 3, 1)
                LAUNCH(16, 0, 1) LAUNCH(16, 1, 1) LAUNCH(16, 2, 1) LAUNCH(16, 3, 1)

                LAUNCH(8, 0, 2) LAUNCH(8, 1, 2) LAUNCH(8, 2, 2) LAUNCH(8, 3, 2)
                LAUNCH(16, 0, 2) LAUNCH(16, 1, 2) LAUNCH(16, 2, 2) LAUNCH(16, 3, 2)

                LAUNCH(8, 0, 3) LAUNCH(8, 1, 3) LAUNCH(8, 2, 3) LAUNCH(8, 3, 3)
                LAUNCH(16, 0, 3) LAUNCH(16, 1, 3) LAUNCH(16, 2, 3) LAUNCH(16, 3, 3)

                LAUNCH(8, 0, 4) LAUNCH(8, 1, 4) LAUNCH(8, 2, 4) LAUNCH(8, 3, 4)
                LAUNCH(16, 0, 4) LAUNCH(16, 1, 4) LAUNCH(16, 2, 4) LAUNCH(16, 3, 4)

                default: TORCH_CHECK(false, "unsupported network: width ", hiddenWidth, ", ", hiddenLayers, " hidden H x H layers");
            }
        })
    );
#undef LAUNCH

    cuda_error_check("Cuda check after kernel call");
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>BilateralFilterCudaBackward(torch::Tensor gradientInputTensor,
                                                                                    torch::Tensor inputTensor,
                                                                                    torch::Tensor outputTensor,
                                                                                    torch::Tensor outputWeightsTensor,
                                                                                    torch::Tensor kernel,
                                                                                    torch::Tensor embedding,
                                                                                    int hiddenWidth,
                                                                                    int hiddenLayers,
                                                                                    int pad_t,
                                                                                    int act,
                                                                                    bool computeInputGradient){

    CHECK_CONTIGUOUS_CUDA(gradientInputTensor);
    CHECK_CONTIGUOUS_CUDA(inputTensor);
    CHECK_CONTIGUOUS_CUDA(kernel);
    CHECK_CONTIGUOUS_CUDA(embedding);
    CHECK_CONTIGUOUS_CUDA(outputTensor);
    CHECK_CONTIGUOUS_CUDA(outputWeightsTensor);
                                                                                    
    torch::Tensor gradientOutputTensor = torch::zeros_like(gradientInputTensor);
    torch::Tensor gradientKernel = torch::zeros_like(kernel);
    torch::Tensor gradientEmbedding = torch::zeros_like(embedding);

    cuda_error_check("beginning");

#define CASE(c, d)                                                      \
    BilateralFilterCudaBackwardFunction<c, d>(gradientInputTensor,      \
                                              inputTensor,              \
                                              outputTensor,             \
                                              outputWeightsTensor,      \
                                              kernel,                   \
                                              embedding,                \
                                              hiddenWidth,              \
                                              hiddenLayers,             \
                                              pad_t,                    \
                                              act,                      \
                                              computeInputGradient,     \
                                              gradientOutputTensor,     \
                                              gradientKernel,           \
                                              gradientEmbedding);
    SWITCH_AB(CASE, BF_CUDA_MAX_CHANNELS, BF_CUDA_MAX_SPATIAL_DIMENSIONS, gradientInputTensor.size(1), gradientInputTensor.dim() - 2);
#undef CASE
    
    return { gradientOutputTensor, gradientKernel, gradientEmbedding };
}