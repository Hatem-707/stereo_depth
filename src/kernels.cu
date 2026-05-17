#include "rust/cxx.h"
#include "stereo_depth/include/kernels.h"
#include <array>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>

constexpr int THREADS = 8;
constexpr int CHANNELS = 384;
constexpr int MAX_DISP = 8; // 8 * 14 = 112 pixel max depth

namespace kernels {

__global__ void
coarse(const float* __restrict__ Left,
       const float* __restrict__ Right,
       int* __restrict__ Disp_Map,
       int width,
       int height)
{
  int gidx = threadIdx.x + blockDim.x * blockIdx.x;
  int gidy = threadIdx.y + blockDim.y * blockIdx.y;
  if (gidy >= height || gidx >= width)
    return;

  float scores[MAX_DISP] = { 0 };
  float norms[MAX_DISP] = { 0 };

  int img_area = width * height;
  int pix_ind = gidy * width + gidx;

  for (int c = 0; c < CHANNELS; c++) {
    float left_ele = Left[c * img_area + pix_ind];
#pragma unroll
    for (int i = 0; i < MAX_DISP; i++) {
      if (gidx - i >= 0) {
        float right_ele = Right[c * img_area + pix_ind - i];
        scores[i] += left_ele * right_ele;
        norms[i] += right_ele * right_ele;
      }
    }
  }

  float max_cost = -FLT_MAX;
  int disp = 0;
  for (int i = 0; i < MAX_DISP; i++) {
    if (gidx - i >= 0) {
      float cost = scores[i] * rsqrtf(norms[i] + 1e-6f);
      if (cost > max_cost) {
        max_cost = cost;
        disp = i;
      }
    }
  }
  Disp_Map[pix_ind] = disp;
}

// FIX: Safe Bilinear using strict coordinate ratios
template<typename T, typename SCALE>
__global__ void
bilinear(const T* __restrict__ src,
         T* __restrict__ dst,
         int2 src_dim,
         int2 dst_dim,
         float val_scale)
{
  int gidx = threadIdx.x + blockDim.x * blockIdx.x;
  int gidy = threadIdx.y + blockDim.y * blockIdx.y;
  if (gidy >= dst_dim.y || gidx >= dst_dim.x)
    return;

  float rx = static_cast<float>(src_dim.x - 1) / max(dst_dim.x - 1, 1);
  float ry = static_cast<float>(src_dim.y - 1) / max(dst_dim.y - 1, 1);

  float sx = gidx * rx;
  float sy = gidy * ry;

  int x0 = min(max((int)sx, 0), src_dim.x - 1);
  int y0 = min(max((int)sy, 0), src_dim.y - 1);
  int x1 = min(x0 + 1, src_dim.x - 1);
  int y1 = min(y0 + 1, src_dim.y - 1);

  float wx = sx - x0;
  float wy = sy - y0;

  float val = (1 - wx) * (1 - wy) * src[y0 * src_dim.x + x0] +
              (wx) * (1 - wy) * src[y0 * src_dim.x + x1] +
              (1 - wx) * wy * src[y1 * src_dim.x + x0] +
              wx * wy * src[y1 * src_dim.x + x1];

  if constexpr (std::is_same_v<SCALE, std::true_type>) {
    dst[gidy * dst_dim.x + gidx] = static_cast<T>(val * val_scale);
  } else {
    dst[gidy * dst_dim.x + gidx] = static_cast<T>(val);
  }
}

// FIX: Average Pooling downsampling to prevent severe Census aliasing
__global__ void
downsample_gray(const uint8_t* __restrict__ src,
                uint8_t* __restrict__ dst,
                int2 src_dim,
                int2 dst_dim)
{
  int gidx = threadIdx.x + blockDim.x * blockIdx.x;
  int gidy = threadIdx.y + blockDim.y * blockIdx.y;
  if (gidx >= dst_dim.x || gidy >= dst_dim.y)
    return;

  float scale_x = static_cast<float>(src_dim.x) / dst_dim.x;
  float scale_y = static_cast<float>(src_dim.y) / dst_dim.y;

  int start_x = gidx * scale_x;
  int start_y = gidy * scale_y;
  int end_x = (gidx + 1) * scale_x;
  int end_y = (gidy + 1) * scale_y;

  if (end_x == start_x)
    end_x++;
  if (end_y == start_y)
    end_y++;

  int sum = 0, count = 0;
  for (int y = start_y; y < end_y && y < src_dim.y; ++y) {
    for (int x = start_x; x < end_x && x < src_dim.x; ++x) {
      sum += src[y * src_dim.x + x];
      count++;
    }
  }
  dst[gidy * dst_dim.x + gidx] = count > 0 ? (sum / count) : 0;
}

__global__ void
cesnsus(const uint8_t* __restrict__ Src, uint64_t* __restrict__ Res, int2 dim)
{
  const auto [w, h] = dim;
  int gidx = threadIdx.x + blockDim.x * blockIdx.x;
  int gidy = threadIdx.y + blockDim.y * blockIdx.y;
  if (gidy >= h || gidx >= w)
    return;

  uint64_t cmpstr{ 0 };
  uint8_t myluma = Src[gidy * w + gidx];
  for (int i = -3; i < 4; i++) {
    int lidy = min(max(gidy + i, 0), h - 1);
    for (int j = -4; j < 5; j++) {
      int lidx = min(max(gidx + j, 0), w - 1);
      cmpstr = (cmpstr << 1) | ((Src[lidy * w + lidx] < myluma) ? 0 : 1);
    }
  }
  Res[gidy * w + gidx] = cmpstr;
}

__global__ void
update_disp(const uint64_t* __restrict__ Left,
            const uint64_t* __restrict__ Right,
            int* __restrict__ Disp_Map,
            int2 dim)
{
  const auto [w, h] = dim;
  int gidx = threadIdx.x + blockDim.x * blockIdx.x;
  int gidy = threadIdx.y + blockDim.y * blockIdx.y;
  if (gidy >= h || gidx >= w)
    return;

  uint64_t lft[3][3];
#pragma unroll
  for (int j = -1; j < 2; j++) {
#pragma unroll
    for (int k = -1; k < 2; k++) {
      lft[j + 1][k + 1] =
        Left[min(max(gidy + j, 0), h - 1) * w + min(max(gidx + k, 0), w - 1)];
    }
  }

  int shift = Disp_Map[gidy * w + gidx];
  int min_cost = INT_MAX;
  int disp_update = 0;

  // Reduced to 9 elements to keep updates controlled
  for (int i = -4; i <= 4; i++) {
    int current_disp = shift + i;
    if (current_disp < 0)
      continue; // Physics Fix: Depth must be positive

    int cost{ 0 };
#pragma unroll
    for (int j = -1; j < 2; j++) {
#pragma unroll
      for (int k = -1; k < 2; k++) {
        int rx = min(max(gidx + k - current_disp, 0), w - 1);
        int ry = min(max(gidy + j, 0), h - 1);
        cost += __popcll(lft[j + 1][k + 1] ^ Right[ry * w + rx])
                << ((j == 0) + (k == 0));
      }
    }
    if (cost < min_cost) {
      min_cost = cost;
      disp_update = i;
    }
  }
  Disp_Map[gidy * w + gidx] = max(shift + disp_update, 0);
}

__global__ void
final_update(const uint64_t* __restrict__ Left,
             const uint64_t* __restrict__ Right,
             const int* __restrict__ Disp_Map,
             float* __restrict__ Res,
             int2 dim)
{
  const auto [w, h] = dim;
  int gidx = threadIdx.x + blockDim.x * blockIdx.x;
  int gidy = threadIdx.y + blockDim.y * blockIdx.y;
  if (gidy >= h || gidx >= w)
    return;

  uint64_t lft[3][3];
#pragma unroll
  for (int j = -1; j < 2; j++) {
#pragma unroll
    for (int k = -1; k < 2; k++) {
      lft[j + 1][k + 1] =
        Left[min(max(gidy + j, 0), h - 1) * w + min(max(gidx + k, 0), w - 1)];
    }
  }

  int disp = Disp_Map[gidy * w + gidx];
  int min_cost = INT_MAX;
  int disp_update = 0;
  int costs[9];
  for (int i = 0; i < 9; i++)
    costs[i] = INT_MAX;

  for (int i = -4; i <= 4; i++) {
    int current_disp = disp + i;
    if (current_disp < 0)
      continue;

    int cost{ 0 };
#pragma unroll
    for (int j = -1; j < 2; j++) {
#pragma unroll
      for (int k = -1; k < 2; k++) {
        int rx = min(max(gidx + k - current_disp, 0), w - 1);
        int ry = min(max(gidy + j, 0), h - 1);
        cost += __popcll(lft[j + 1][k + 1] ^ Right[ry * w + rx])
                << ((j == 0) + (k == 0));
      }
    }
    costs[i + 4] = cost;
    if (cost < min_cost) {
      min_cost = cost;
      disp_update = i;
    }
  }

  // Parabolic checks
  if (disp_update == -4 || disp_update == 4 ||
      costs[disp_update + 4 - 1] == INT_MAX ||
      costs[disp_update + 4 + 1] == INT_MAX) {
    Res[gidy * w + gidx] = static_cast<float>(max(disp + disp_update, 0));
  } else {
    int c_prev = costs[disp_update + 4 - 1];
    int c_curr = costs[disp_update + 4]; // min_cost
    int c_next = costs[disp_update + 4 + 1];

    float num = static_cast<float>(c_prev - c_next);
    float denom = static_cast<float>(2 * (c_prev - 2 * c_curr + c_next));

    float subpixel = 0.0f;
    if (denom > 0.001f) {
      subpixel = num / denom;
    }
    Res[gidy * w + gidx] =
      static_cast<float>(max(disp + disp_update, 0)) +
      ((subpixel > -1.f && subpixel < 1.f) ? subpixel : 0.f);
  }
}

// Joint bilateral filter: 5×5 window, spatial sigma = 2.0, range sigma = 0.1
// (normalized)
__global__ void
bilateral_filter(const float* __restrict__ disp_in,
                 float* __restrict__ disp_out,
                 const uint8_t* __restrict__ guide,
                 int2 dim)
{
  const int w = dim.x, h = dim.y;
  int gidx = threadIdx.x + blockDim.x * blockIdx.x;
  int gidy = threadIdx.y + blockDim.y * blockIdx.y;
  if (gidx >= w || gidy >= h)
    return;

  constexpr int RADIUS = 2;       // 5×5 window
  constexpr float SIGMA_S = 2.0f; // spatial sigma
  constexpr float SIGMA_R = 0.1f; // range sigma (intensity in [0,1])
  constexpr float INV_2S2_S = 1.0f / (2.0f * SIGMA_S * SIGMA_S);
  constexpr float INV_2S2_R = 1.0f / (2.0f * SIGMA_R * SIGMA_R);

  float center_val = guide[gidy * w + gidx] / 255.0f; // normalize to [0,1]
  float sum_weight = 0.0f;
  float sum_weighted = 0.0f;

// Unroll 5×5 loop for performance
#pragma unroll
  for (int dy = -RADIUS; dy <= RADIUS; ++dy) {
#pragma unroll
    for (int dx = -RADIUS; dx <= RADIUS; ++dx) {
      int nx = min(max(gidx + dx, 0), w - 1);
      int ny = min(max(gidy + dy, 0), h - 1);

      float spatial_dist = dx * dx + dy * dy;
      float range_diff = guide[ny * w + nx] / 255.0f - center_val;
      float weight = expf(-spatial_dist * INV_2S2_S) *
                     expf(-range_diff * range_diff * INV_2S2_R);

      sum_weight += weight;
      sum_weighted += weight * disp_in[ny * w + nx];
    }
  }

  disp_out[gidy * w + gidx] = (sum_weight > 0.0f) ? (sum_weighted / sum_weight)
                                                  : disp_in[gidy * w + gidx];
}

} // namespace kernels

int*
intial_map(rust::Slice<const rust::f32> ft_left,
           rust::Slice<const rust::f32> ft_right,
           std::array<rust::u32, 2> img_dims)
{
  float* Left = nullptr;
  float* Right = nullptr;
  int* Disp_Map = nullptr;

  int scaled_width = img_dims[0] / 14;
  int scaled_height = img_dims[1] / 14;
  int scaled_area = scaled_height * scaled_width;

  cudaMalloc((void**)&Left, ft_left.length() * sizeof(float));
  cudaMalloc((void**)&Right, ft_right.length() * sizeof(float));
  cudaMalloc((void**)&Disp_Map, scaled_area * sizeof(int));

  cudaMemcpy(Left,
             ft_left.data(),
             ft_left.length() * sizeof(float),
             cudaMemcpyHostToDevice);
  cudaMemcpy(Right,
             ft_right.data(),
             ft_right.length() * sizeof(float),
             cudaMemcpyHostToDevice);

  dim3 grid((scaled_width + THREADS - 1) / THREADS,
            (scaled_height + THREADS - 1) / THREADS);
  dim3 block(THREADS, THREADS);

  kernels::coarse<<<grid, block>>>(
    Left, Right, Disp_Map, scaled_width, scaled_height);

  cudaFree(Left);
  cudaFree(Right);
  return Disp_Map;
}

void
disparty_map(rust::Slice<const rust::f32> ft_left,
             rust::Slice<const rust::f32> ft_right,
             rust::Slice<const rust::u8> gray_left,
             rust::Slice<const rust::u8> gray_right,
             rust::Slice<rust::f32> res,
             std::array<rust::u32, 2> img_dims)
{
  int w = img_dims[0];
  int h = img_dims[1];

  int* d_disp_curr = intial_map(ft_left, ft_right, img_dims);
  int prev_scale = 14;

  uint8_t* d_gray_left_full;
  uint8_t* d_gray_right_full;
  cudaMalloc((void**)&d_gray_left_full, w * h * sizeof(uint8_t));
  cudaMalloc((void**)&d_gray_right_full, w * h * sizeof(uint8_t));
  cudaMemcpy(d_gray_left_full,
             gray_left.data(),
             w * h * sizeof(uint8_t),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_gray_right_full,
             gray_right.data(),
             w * h * sizeof(uint8_t),
             cudaMemcpyHostToDevice);

  int scales[] = { 7, 3, 1 };
  dim3 block(THREADS, THREADS);

  for (int s : scales) {
    int cur_w = w / s;
    int cur_h = h / s;
    int2 cur_dim{ cur_w, cur_h };
    int prev_w = w / prev_scale;
    int prev_h = h / prev_scale;
    int2 prev_dim{ prev_w, prev_h };

    dim3 grid((cur_w + THREADS - 1) / THREADS, (cur_h + THREADS - 1) / THREADS);

    // 1. Upsample Disparity Map (using strict ratios)
    int* d_disp_next = nullptr;
    cudaMalloc((void**)&d_disp_next, cur_w * cur_h * sizeof(int));
    float disp_scale = static_cast<float>(prev_scale) / static_cast<float>(s);
    kernels::bilinear<int, std::true_type><<<grid, block>>>(
      d_disp_curr, d_disp_next, prev_dim, cur_dim, disp_scale);
    cudaDeviceSynchronize();
    cudaFree(d_disp_curr);
    d_disp_curr = d_disp_next;

    // 2. Safely average-pool downsample the Grayscale images
    uint8_t *d_gray_l_cur = nullptr, *d_gray_r_cur = nullptr;
    cudaMalloc((void**)&d_gray_l_cur, cur_w * cur_h * sizeof(uint8_t));
    cudaMalloc((void**)&d_gray_r_cur, cur_w * cur_h * sizeof(uint8_t));
    int2 full_dim{ w, h };
    kernels::downsample_gray<<<grid, block>>>(
      d_gray_left_full, d_gray_l_cur, full_dim, cur_dim);
    kernels::downsample_gray<<<grid, block>>>(
      d_gray_right_full, d_gray_r_cur, full_dim, cur_dim);
    cudaDeviceSynchronize();

    // 3. Census Transform
    uint64_t *d_census_l = nullptr, *d_census_r = nullptr;
    cudaMalloc((void**)&d_census_l, cur_w * cur_h * sizeof(uint64_t));
    cudaMalloc((void**)&d_census_r, cur_w * cur_h * sizeof(uint64_t));
    kernels::cesnsus<<<grid, block>>>(d_gray_l_cur, d_census_l, cur_dim);
    kernels::cesnsus<<<grid, block>>>(d_gray_r_cur, d_census_r, cur_dim);
    cudaDeviceSynchronize();
    cudaFree(d_gray_l_cur);
    cudaFree(d_gray_r_cur);

    if (s > 1) {
      kernels::update_disp<<<grid, block>>>(
        d_census_l, d_census_r, d_disp_curr, cur_dim);
    } else {
      // --- compute raw float disparity ---
      float* d_res_float = nullptr;
      cudaMalloc((void**)&d_res_float, cur_w * cur_h * sizeof(float));
      kernels::final_update<<<grid, block>>>(
        d_census_l, d_census_r, d_disp_curr, d_res_float, cur_dim);
      cudaDeviceSynchronize();

      // --- apply bilateral filter (joint with left grayscale) ---
      float* d_res_filtered = nullptr;
      cudaMalloc((void**)&d_res_filtered, cur_w * cur_h * sizeof(float));
      kernels::bilateral_filter<<<grid, block>>>(
        d_res_float, d_res_filtered, d_gray_left_full, cur_dim);
      cudaDeviceSynchronize();

      // --- copy filtered result to host output ---
      cudaMemcpy(res.data(),
                 d_res_filtered,
                 cur_w * cur_h * sizeof(float),
                 cudaMemcpyDeviceToHost);

      // --- cleanup ---
      cudaFree(d_res_float);
      cudaFree(d_res_filtered);
    }

    prev_scale = s;
  }

  cudaFree(d_disp_curr);
  cudaFree(d_gray_left_full);
  cudaFree(d_gray_right_full);
}