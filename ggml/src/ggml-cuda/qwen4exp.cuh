#pragma once

#include "common.cuh"

// fused op chains of the Qwen4 (qwen4exp) decode graph, matched in fusion.cu

// shared expert gate: dst = base + shexp * sigmoid(w . x), one gate value per token
void ggml_cuda_op_q4_shexp_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
        const ggml_tensor * shexp, const ggml_tensor * base, ggml_tensor * dst);

// Gated DeltaNet causal conv: CONCAT(past, cur^T) -> state store of the last K1 columns -> SSM_CONV -> SILU
#define GGML_CUDA_Q4_CONV_MAX_TS 8

struct ggml_cuda_q4_conv_args {
    const float * past;  int64_t past_s1, past_s2;  // [K1, C, S]
    const float * cur;   int64_t cur_s1,  cur_s2;   // [C, Ts, S]
    const float * w;                                // [K1 + 1, C]
    float *       state; int64_t state_s1;          // [K1*C, S]
    float *       dst;   int64_t dst_s1,  dst_s2;   // [C, Ts, S]
    int64_t C, K1, Ts, S;
};

void ggml_cuda_op_q4_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_q4_conv_args & args);
