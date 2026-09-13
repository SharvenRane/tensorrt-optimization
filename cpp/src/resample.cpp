#include "resample.h"

#include <algorithm>
#include <cmath>

namespace prep {

namespace {

double bilinear_filter(double x) {
    x = std::fabs(x);
    return x < 1.0 ? 1.0 - x : 0.0;
}

inline uint8_t clip8(int v) {
    int s = v >> kPrecisionBits;
    return static_cast<uint8_t>(std::clamp(s, 0, 255));
}

}  // namespace

AxisCoeffs precompute_axis(int in_size, int out_size) {
    // Pillow passes the box edges as float, then widens to double.
    const float in0 = 0.0f;
    const float in1 = static_cast<float>(in_size);
    double scale = static_cast<double>(in1 - in0) / out_size;
    double filterscale = scale < 1.0 ? 1.0 : scale;
    double support = 1.0 * filterscale;  // bilinear support is 1.0

    AxisCoeffs c;
    c.in_size = in_size;
    c.out_size = out_size;
    c.ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    c.bounds.assign(2 * out_size, 0);
    c.weights.assign(static_cast<size_t>(out_size) * c.ksize, 0);

    std::vector<double> k(c.ksize);
    for (int xx = 0; xx < out_size; ++xx) {
        double center = in0 + (xx + 0.5) * scale;
        double ss = 1.0 / filterscale;
        int xmin = static_cast<int>(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;

        double ww = 0.0;
        for (int x = 0; x < xmax; ++x) {
            k[x] = bilinear_filter((x + xmin - center + 0.5) * ss);
            ww += k[x];
        }
        for (int x = 0; x < xmax; ++x) {
            double v = ww != 0.0 ? k[x] / ww : k[x];
            // normalize_coeffs_8bpc: round half away from zero into fixed point
            int32_t q = v < 0 ? static_cast<int32_t>(-0.5 + v * (1 << kPrecisionBits))
                              : static_cast<int32_t>(0.5 + v * (1 << kPrecisionBits));
            c.weights[static_cast<size_t>(xx) * c.ksize + x] = q;
        }
        c.bounds[2 * xx] = xmin;
        c.bounds[2 * xx + 1] = xmax;
    }
    return c;
}

ResizePlan make_plan(int in_w, int in_h, int out_w, int out_h) {
    ResizePlan p;
    p.in_w = in_w;
    p.in_h = in_h;
    p.out_w = out_w;
    p.out_h = out_h;
    p.horiz = precompute_axis(in_w, out_w);
    p.vert = precompute_axis(in_h, out_h);
    p.row_first = p.vert.bounds[0];
    int row_last = p.vert.bounds[2 * out_h - 2] + p.vert.bounds[2 * out_h - 1];
    p.mid_h = row_last - p.row_first;
    for (int i = 0; i < out_h; ++i) p.vert.bounds[2 * i] -= p.row_first;
    return p;
}

void resize_u8_cpu(const ResizePlan& p, const uint8_t* src, uint8_t* mid, uint8_t* dst) {
    const int kh = p.horiz.ksize;
    for (int yy = 0; yy < p.mid_h; ++yy) {
        const uint8_t* row = src + static_cast<size_t>(yy + p.row_first) * p.in_w;
        for (int xx = 0; xx < p.out_w; ++xx) {
            int xmin = p.horiz.bounds[2 * xx];
            int xmax = p.horiz.bounds[2 * xx + 1];
            const int32_t* k = &p.horiz.weights[static_cast<size_t>(xx) * kh];
            int ss = 1 << (kPrecisionBits - 1);
            for (int x = 0; x < xmax; ++x) ss += row[x + xmin] * k[x];
            mid[static_cast<size_t>(yy) * p.out_w + xx] = clip8(ss);
        }
    }
    const int kv = p.vert.ksize;
    for (int yy = 0; yy < p.out_h; ++yy) {
        int ymin = p.vert.bounds[2 * yy];
        int ymax = p.vert.bounds[2 * yy + 1];
        const int32_t* k = &p.vert.weights[static_cast<size_t>(yy) * kv];
        for (int xx = 0; xx < p.out_w; ++xx) {
            int ss = 1 << (kPrecisionBits - 1);
            for (int y = 0; y < ymax; ++y)
                ss += mid[static_cast<size_t>(y + ymin) * p.out_w + xx] * k[y];
            dst[static_cast<size_t>(yy) * p.out_w + xx] = clip8(ss);
        }
    }
}

void normalize_gray_to_chw_cpu(const uint8_t* src, int w, int h, float* dst) {
    const size_t plane = static_cast<size_t>(w) * h;
    for (int c = 0; c < 3; ++c) {
        for (size_t i = 0; i < plane; ++i) {
            float v = static_cast<float>(src[i]) / 255.0f;
            dst[c * plane + i] = (v - kMean[c]) / kStd[c];
        }
    }
}

}  // namespace prep
