// Pillow compatible bilinear resampling coefficients and the CPU reference path.
//
// torchvision's Resize on a PIL image calls Image.resize(..., BILINEAR), which is not
// textbook bilinear interpolation. When downscaling, Pillow widens the triangle filter by
// the scale factor (antialiasing), runs two separable passes, and does the arithmetic in
// 22 bit fixed point with a uint8 intermediate. A model trained on that preprocessing
// sees slightly different pixels from a naive bilinear resize, so the deployment path
// reproduces Pillow exactly rather than approximately.
#pragma once

#include <cstdint>
#include <vector>

namespace prep {

constexpr int kPrecisionBits = 32 - 8 - 2;

// One resampling axis: for each output index, the first input index, the tap count,
// and ksize fixed point weights (unused trailing weights are zero).
struct AxisCoeffs {
    int in_size = 0;
    int out_size = 0;
    int ksize = 0;
    std::vector<int32_t> bounds;   // 2 * out_size: xmin, count
    std::vector<int32_t> weights;  // out_size * ksize
};

AxisCoeffs precompute_axis(int in_size, int out_size);

// Two pass plan for resizing an in_h x in_w image to out_h x out_w, matching
// Pillow's ImagingResampleInner: horizontal pass over only the rows the vertical pass
// will read, then a vertical pass whose bounds are shifted by the first used row.
struct ResizePlan {
    int in_w = 0, in_h = 0, out_w = 0, out_h = 0;
    int row_first = 0;  // first source row used by the vertical pass
    int mid_h = 0;      // rows in the intermediate image
    AxisCoeffs horiz;
    AxisCoeffs vert;    // bounds already shifted by row_first
};

ResizePlan make_plan(int in_w, int in_h, int out_w, int out_h);

// ImageNet normalisation constants, as float32 to match torchvision exactly.
constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};

// Reference implementations on the CPU.
void resize_u8_cpu(const ResizePlan& plan, const uint8_t* src, uint8_t* mid, uint8_t* dst);

// Grayscale uint8 (already resized) to a normalised 3 x H x W float tensor, replicating
// the single channel the way PIL's convert("RGB") does.
void normalize_gray_to_chw_cpu(const uint8_t* src, int w, int h, float* dst);

}  // namespace prep
