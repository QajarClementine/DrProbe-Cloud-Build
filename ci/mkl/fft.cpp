// Isolated oneMKL DFTI test. x is the fast, contiguous coordinate.
#include <mkl.h>
#include <mkl_dfti.h>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using C = std::complex<float>;
using Z = std::complex<double>;
using Grid = std::vector<C>;
static_assert(sizeof(C) == 2 * sizeof(float) && sizeof(MKL_LONG) == 4);
#if !defined(_M_X64) || !defined(_MT) || defined(_DLL) || defined(MKL_ILP64)
#error Require x64, static CRT and LP64.
#endif

void check(MKL_LONG status) {
    if (status != DFTI_NO_ERROR) throw std::runtime_error(DftiErrorMessage(status));
}

Grid input(int w, int h, bool impulse) {
    Grid z(w*h);
    if (impulse) {
        z[3*w+5] = {0.75f, -0.5f};
    } else {
        std::uint32_t seed = 0x56789u + 257u * w + h;
        auto value = [&]() {
            seed = 1664525u * seed + 1013904223u;
            return (int(seed >> 16) - 32768) / 32768.0f;
        };
        for (auto& v : z) {
            const float re = value();
            v = C(re, value());
        }
    }
    return z;
}

// Direct separable DFT in double precision, with no FFT or oneMKL calls.
std::vector<Z> reference(const Grid& z, int w, int h) {
    const double tau = 2.0 * std::acos(-1.0);
    std::vector<Z> wx(w), wy(h), tmp(w*h), out(w*h);
    for (int k=0; k<w; ++k) wx[k] = std::polar(1.0, -tau*k/w);
    for (int j=0; j<h; ++j) wy[j] = std::polar(1.0, -tau*j/h);
    for (int y=0; y<h; ++y)
        for (int k=0; k<w; ++k) {
            Z sum{};
            for (int x=0; x<w; ++x) sum += Z(z[y*w+x]) * wx[(x*k)%w];
            tmp[y*w+k] = sum;
        }
    for (int j=0; j<h; ++j)
        for (int y=0; y<h; ++y) {
            const Z phase = wy[(y*j)%h];
            for (int k=0; k<w; ++k) out[j*w+k] += phase * tmp[y*w+k];
        }
    return out;
}

struct Error {
    double squared=0, energy=0, peak=0, maximum=0;
    void add(Z got, Z expected) {
        if (!std::isfinite(std::abs(got)) || !std::isfinite(std::abs(expected)))
            throw std::runtime_error("Nonfinite FFT or reference value");
        const double diff = std::abs(got - expected);
        squared += diff * diff;
        energy += std::norm(expected);
        maximum = std::max(maximum, diff);
        peak = std::max(peak, std::abs(expected));
    }
    void print(const char* name) const {
        if (energy <= 0 || peak <= 0) throw std::runtime_error("Empty reference");
        std::cout << "METRIC " << name << " " << std::sqrt(squared/energy)
                  << " " << maximum << " " << maximum/peak << "\n";
    }
};

void probe(int w, int h, bool impulse) {
    const auto original = input(w,h,impulse);
    const int n = w*h;
    const std::string id = std::to_string(w) + "x" + std::to_string(h);
    std::cout << "GRID " << id << " " << (impulse ? "impulse" : "lcg") << "\n";
    MKL_LONG lengths[2] = {h,w};
    DFTI_DESCRIPTOR_HANDLE plan = nullptr;
    check(DftiCreateDescriptor(&plan, DFTI_SINGLE, DFTI_COMPLEX, 2, lengths));
    check(DftiCommitDescriptor(plan));
    float forward_scale=0, backward_scale=0;
    check(DftiGetValue(plan, DFTI_FORWARD_SCALE, &forward_scale));
    check(DftiGetValue(plan, DFTI_BACKWARD_SCALE, &backward_scale));
    if (forward_scale != 1 || backward_scale != 1) throw std::runtime_error("Unexpected DFTI scale");
    Grid raw = original, back = original;
    check(DftiComputeForward(plan, raw.data()));
    const Grid frequency = raw;
    check(DftiComputeBackward(plan, raw.data()));
    check(DftiComputeBackward(plan, back.data()));
    check(DftiFreeDescriptor(&plan));

    const auto ref = reference(original,w,h);
    Error ef, eb, er;
    for (int y=0; y<h; ++y)
        for (int x=0; x<w; ++x) {
            int i = y*w+x;
            ef.add(Z(frequency[i]), ref[i]);
            // Positive-sign, unscaled DFT at k equals the negative-sign DFT at -k.
            eb.add(Z(back[i]), ref[((h-y)%h)*w + (w-x)%w]);
            er.add(Z(raw[i])/double(n), Z(original[i]));
        }
    ef.print("forward");
    eb.print("backward");
    er.print("roundtrip");
    std::ofstream file(id + ".bin", std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    const Grid* blocks[] = {&original, &frequency, &back, &raw};
    for (auto block : blocks)
        file.write(reinterpret_cast<const char*>(block->data()), n*sizeof(C));
    file.close();
}

int main() try {
    std::cout << std::setprecision(17);
    char version[512] = {};
    mkl_get_version_string(version, sizeof(version));
    std::cout << "MKL " << version << "\nMSC " << _MSC_FULL_VER
              << "\nTHREADS " << mkl_get_max_threads() << "\n";
    probe(17,13,true);
    probe(96,70,false);
    probe(257,193,false);
    probe(512,384,false);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
