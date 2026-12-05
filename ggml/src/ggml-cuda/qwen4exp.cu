#include "qwen4exp.cuh"

// one block per (256 outputs, token): every block recomputes the K-long gate dot product, which is cheap next to a launch
static __global__ void q4_shexp_gate_f32(
        const float * __restrict__ w, const float * __restrict__ x, const float * __restrict__ shexp, const float * base,
        float * dst, const int K, const int E, const int64_t sx1, const int64_t ss1, const int64_t sb1, const int64_t sd1) {
    const int t = blockIdx.y;
    x += t*sx1;

    float sum = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        sum += w[k]*x[k];
    }
    sum = warp_reduce_sum(sum);

    __shared__ float buf[32];
    const int warp = threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    if (lane == 0) {
        buf[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        sum = lane < (int) (blockDim.x / WARP_SIZE) ? buf[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            buf[0] = sum;
        }
    }
    __syncthreads();

    // as SIGMOID, MUL and ADD compute it, without contracting the multiply-add
    const float g = 1.0f / (1.0f + expf(-buf[0]));
    const int   e = blockIdx.x*blockDim.x + threadIdx.x;
    if (e < E) {
        // base may be dst in place: each thread reads its element before writing it
        dst[e + t*sd1] = __fadd_rn(base[e + t*sb1], __fmul_rn(shexp[e + t*ss1], g));
    }
}

void ggml_cuda_op_q4_shexp_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
        const ggml_tensor * shexp, const ggml_tensor * base, ggml_tensor * dst) {
    const int K = (int) w->ne[0];
    const int E = (int) dst->ne[0];
    const int T = (int) dst->ne[1];
    const int block_size = 256;
    const dim3 grid((E + block_size - 1) / block_size, T, 1);
    q4_shexp_gate_f32<<<grid, block_size, 0, ctx.stream()>>>(
        (const float *) w->data, (const float *) x->data, (const float *) shexp->data, (const float *) base->data, (float *) dst->data,
        K, E, x->nb[1]/sizeof(float), shexp->nb[1]/sizeof(float), base->nb[1]/sizeof(float), dst->nb[1]/sizeof(float));
}

// one thread per channel and sequence: it reads all K1 past values before it stores the new state, so the state may be
// the past in place
template <int K1>
static __global__ void q4_conv_f32(const ggml_cuda_q4_conv_args a) {
    const int64_t c = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t s = blockIdx.y;
    if (c >= a.C) {
        return;
    }
    constexpr int MAX_TS = GGML_CUDA_Q4_CONV_MAX_TS;
    const int Ts = (int) a.Ts;

    float v[K1 + MAX_TS];
    const float * past = a.past + c*a.past_s1 + s*a.past_s2;
#pragma unroll
    for (int j = 0; j < K1; ++j) {
        v[j] = past[j];
    }
    const float * cur = a.cur + c + s*a.cur_s2;
#pragma unroll
    for (int t = 0; t < MAX_TS; ++t) {
        v[K1 + t] = t < Ts ? cur[t*a.cur_s1] : 0.0f;
    }

    float w[K1 + 1];
    const float * wc = a.w + c*(K1 + 1);
#pragma unroll
    for (int k = 0; k <= K1; ++k) {
        w[k] = wc[k];
    }

    // the state store: the last K1 columns of [past, cur]
    float * st = a.state + c*K1 + s*a.state_s1;
#pragma unroll
    for (int t = 0; t < MAX_TS; ++t) {
        if (t == Ts) {
#pragma unroll
            for (int j = 0; j < K1; ++j) {
                st[j] = v[t + j];
            }
        }
    }

    float * dst = a.dst + c + s*a.dst_s2;
#pragma unroll
    for (int t = 0; t < MAX_TS; ++t) {
        if (t < Ts) {
            // as ssm_conv sums the taps, then silu
            float sumf = 0.0f;
#pragma unroll
            for (int k = 0; k <= K1; ++k) {
                sumf += v[t + k]*w[k];
            }
            dst[t*a.dst_s1] = sumf / (1.0f + expf(-sumf));
        }
    }
}

void ggml_cuda_op_q4_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_q4_conv_args & args) {
    GGML_ASSERT(args.Ts >= 1 && args.Ts <= GGML_CUDA_Q4_CONV_MAX_TS);
    const int block_size = 256;
    const dim3 grid((args.C + block_size - 1) / block_size, args.S, 1);
    switch (args.K1) {
        case 3: q4_conv_f32<3><<<grid, block_size, 0, ctx.stream()>>>(args); break;
        case 1: q4_conv_f32<1><<<grid, block_size, 0, ctx.stream()>>>(args); break;
        case 2: q4_conv_f32<2><<<grid, block_size, 0, ctx.stream()>>>(args); break;
        default: GGML_ABORT("unsupported conv width");
    }
}
