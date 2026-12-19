// Threaded dense matrix multiplication: a compute-bound, SIMD-friendly workload.
//
// Usage: matrix [N [THREADS [naive|tiled|slow|serial|transposed]]]
// Defaults below are chosen so a profile takes a fraction of a second on a
// laptop; raise N for a longer run.  The checksum keeps the compiler from
// eliding the multiply.  Every kernel does the same FLOPs: contiguous i-k-j,
// cache blocking, strided i-j-k (VTune's multiply1), the same loop on one
// thread, and i-j-k over a transposed B with a 4x4 unroll.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using Value = double;

namespace {

enum class Kernel { kNaive, kTiled, kSlow, kSerial, kTransposed };

// 1024 with four threads takes 0.36 s (naive) / 0.16 s (tiled) on an
// i7-6600U; 2048 takes 2.9 s naive, 1.3 s tiled, 5.0 s serial (one thread)
// and 0.86 s transposed here. The slow kernel took 105 s under a heavier
// desktop load. The default stays short.
constexpr std::size_t kDefaultN = 1024;
constexpr std::size_t kMaxThreads = 16;

// 64 doubles = 512 B: a block row stays in L1 while the inner loop walks B.
// Measured on an i7-6600U: 1.2 s at N=2048 versus 3.0 s for the naive kernel.
constexpr std::size_t kBlock = 64;

struct Matrix {
  std::size_t n;
  std::vector<Value> data;

  explicit Matrix(std::size_t size) : n(size), data(size * size, 0.0) {}

  Value* row(std::size_t i) { return data.data() + i * n; }
  const Value* row(std::size_t i) const { return data.data() + i * n; }
};

void initialize(Matrix& a, Matrix& b) {
  for (std::size_t i = 0; i < a.n; ++i) {
    Value* ar = a.row(i);
    Value* br = b.row(i);
    for (std::size_t j = 0; j < a.n; ++j) {
      ar[j] = static_cast<Value>((i + 2 * j) % 17) * 0.25;
      br[j] = static_cast<Value>((2 * i - j + 34) % 19) * 0.125;
    }
  }
}

// i-k-j order: the innermost loop is a contiguous dot product that compilers
// vectorize without any aliasing hints.
void multiply_naive(const Matrix& a, const Matrix& b, Matrix& c,
                    std::size_t first_row, std::size_t last_row) {
  for (std::size_t i = first_row; i < last_row; ++i) {
    Value* cr = c.row(i);
    for (std::size_t k = 0; k < a.n; ++k) {
      const Value aik = a.row(i)[k];
      const Value* br = b.row(k);
      for (std::size_t j = 0; j < a.n; ++j) {
        cr[j] += aik * br[j];
      }
    }
  }
}

// Cache blocking keeps a slice of A and B in L1/L2 between passes over C.
void multiply_tiled(const Matrix& a, const Matrix& b, Matrix& c,
                    std::size_t first_row, std::size_t last_row) {
  for (std::size_t ii = first_row; ii < last_row; ii += kBlock) {
    const std::size_t iend = std::min(ii + kBlock, last_row);
    for (std::size_t kk = 0; kk < a.n; kk += kBlock) {
      const std::size_t kend = std::min(kk + kBlock, a.n);
      for (std::size_t jj = 0; jj < a.n; jj += kBlock) {
        const std::size_t jend = std::min(jj + kBlock, a.n);
        for (std::size_t i = ii; i < iend; ++i) {
          Value* cr = c.row(i);
          const Value* ar = a.row(i);
          for (std::size_t k = kk; k < kend; ++k) {
            const Value aik = ar[k];
            const Value* br = b.row(k);
            for (std::size_t j = jj; j < jend; ++j) {
              cr[j] += aik * br[j];
            }
          }
        }
      }
    }
  }
}

// i-j-k order, like VTune's sample multiply1: each step of the inner loop
// reads b[k][j] one whole row (N*8 bytes) away from the previous one. The
// dot product cannot be vectorized and every access touches a new cache line.
// Measured on an i7-6600U at N=2048 with clang++-19 -O3: 105 s here, close to
// VTune's prebuilt multiply1 (97 s), versus 4.4 s naive and 1.7 s tiled under
// the same desktop load. Same FLOPs, different memory access order.
void multiply_slow(const Matrix& a, const Matrix& b, Matrix& c,
                   std::size_t first_row, std::size_t last_row) {
  for (std::size_t i = first_row; i < last_row; ++i) {
    Value* cr = c.row(i);
    const Value* ar = a.row(i);
    for (std::size_t j = 0; j < a.n; ++j) {
      Value sum = cr[j];
      for (std::size_t k = 0; k < a.n; ++k) {
        sum += ar[k] * b.row(k)[j];
      }
      cr[j] = sum;
    }
  }
}

// Transpose B once so the i-j-k inner loop becomes contiguous. The transpose
// is serial and sits inside the timed region, like VTune's multiply5; the
// 4x4 unroll reuses four A values across four rows of Bᵀ. Measured on an
// i7-6600U at N=2048 with clang++-19 -O3: 0.86 s here, versus 2.9 s naive.
void transpose_b(const Matrix& b, Matrix& bt) {
  for (std::size_t i = 0; i < b.n; ++i) {
    const Value* br = b.row(i);
    for (std::size_t j = 0; j < b.n; ++j) {
      bt.row(j)[i] = br[j];
    }
  }
}

void multiply_transposed(const Matrix& a, const Matrix& bt, Matrix& c,
                         std::size_t first_row, std::size_t last_row) {
  std::size_t i = first_row;
  for (; i + 4 <= last_row; i += 4) {
    const Value* ar0 = a.row(i);
    const Value* ar1 = a.row(i + 1);
    const Value* ar2 = a.row(i + 2);
    const Value* ar3 = a.row(i + 3);
    Value* cr0 = c.row(i);
    Value* cr1 = c.row(i + 1);
    Value* cr2 = c.row(i + 2);
    Value* cr3 = c.row(i + 3);
    for (std::size_t j = 0; j + 4 <= a.n; j += 4) {
      const Value* b0 = bt.row(j);
      const Value* b1 = bt.row(j + 1);
      const Value* b2 = bt.row(j + 2);
      const Value* b3 = bt.row(j + 3);
      Value s00 = cr0[j], s01 = cr0[j + 1], s02 = cr0[j + 2], s03 = cr0[j + 3];
      Value s10 = cr1[j], s11 = cr1[j + 1], s12 = cr1[j + 2], s13 = cr1[j + 3];
      Value s20 = cr2[j], s21 = cr2[j + 1], s22 = cr2[j + 2], s23 = cr2[j + 3];
      Value s30 = cr3[j], s31 = cr3[j + 1], s32 = cr3[j + 2], s33 = cr3[j + 3];
      for (std::size_t k = 0; k < a.n; ++k) {
        const Value a0 = ar0[k], a1 = ar1[k], a2 = ar2[k], a3 = ar3[k];
        const Value v0 = b0[k], v1 = b1[k], v2 = b2[k], v3 = b3[k];
        s00 += a0 * v0; s01 += a0 * v1; s02 += a0 * v2; s03 += a0 * v3;
        s10 += a1 * v0; s11 += a1 * v1; s12 += a1 * v2; s13 += a1 * v3;
        s20 += a2 * v0; s21 += a2 * v1; s22 += a2 * v2; s23 += a2 * v3;
        s30 += a3 * v0; s31 += a3 * v1; s32 += a3 * v2; s33 += a3 * v3;
      }
      cr0[j] = s00; cr0[j + 1] = s01; cr0[j + 2] = s02; cr0[j + 3] = s03;
      cr1[j] = s10; cr1[j + 1] = s11; cr1[j + 2] = s12; cr1[j + 3] = s13;
      cr2[j] = s20; cr2[j + 1] = s21; cr2[j + 2] = s22; cr2[j + 3] = s23;
      cr3[j] = s30; cr3[j + 1] = s31; cr3[j + 2] = s32; cr3[j + 3] = s33;
    }
    for (std::size_t j = (a.n / 4) * 4; j < a.n; ++j) {
      const Value* bj = bt.row(j);
      for (std::size_t r = 0; r < 4; ++r) {
        const Value* ar = a.row(i + r);
        Value* cr = c.row(i + r);
        Value sum = cr[j];
        for (std::size_t k = 0; k < a.n; ++k) {
          sum += ar[k] * bj[k];
        }
        cr[j] = sum;
      }
    }
  }
  for (; i < last_row; ++i) {
    const Value* ar = a.row(i);
    Value* cr = c.row(i);
    for (std::size_t j = 0; j < a.n; ++j) {
      const Value* bj = bt.row(j);
      Value sum = cr[j];
      for (std::size_t k = 0; k < a.n; ++k) {
        sum += ar[k] * bj[k];
      }
      cr[j] = sum;
    }
  }
}

std::size_t parse_number(const char* text, std::size_t fallback) {
  char* end = nullptr;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (*text == '\0' || *end != '\0' || value == 0) {
    return fallback;
  }
  return static_cast<std::size_t>(value);
}

Kernel parse_kernel(const char* text) {
  const std::string name = text;
  if (name == "tiled") {
    return Kernel::kTiled;
  }
  if (name == "slow") {
    return Kernel::kSlow;
  }
  if (name == "serial") {
    return Kernel::kSerial;
  }
  if (name == "transposed") {
    return Kernel::kTransposed;
  }
  return Kernel::kNaive;
}

const char* kernel_name(Kernel kernel) {
  switch (kernel) {
    case Kernel::kTiled:
      return "tiled";
    case Kernel::kSlow:
      return "slow";
    case Kernel::kSerial:
      return "serial";
    case Kernel::kTransposed:
      return "transposed";
    case Kernel::kNaive:
      return "naive";
  }
  return "naive";
}

void run_kernel(Kernel kernel, const Matrix& a, const Matrix& b, Matrix& c,
                const Matrix& bt, std::size_t first_row, std::size_t last_row) {
  switch (kernel) {
    case Kernel::kTiled:
      multiply_tiled(a, b, c, first_row, last_row);
      break;
    case Kernel::kSlow:
      multiply_slow(a, b, c, first_row, last_row);
      break;
    case Kernel::kSerial:
      // Same i-k-j loop; main runs the full range with no workers: 5.0 s at 2048.
      multiply_naive(a, b, c, first_row, last_row);
      break;
    case Kernel::kTransposed:
      multiply_transposed(a, bt, c, first_row, last_row);
      break;
    case Kernel::kNaive:
      multiply_naive(a, b, c, first_row, last_row);
      break;
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::size_t n = argc > 1 ? parse_number(argv[1], kDefaultN) : kDefaultN;
  const Kernel kernel = argc > 3 ? parse_kernel(argv[3]) : Kernel::kNaive;
  const std::size_t hardware = std::thread::hardware_concurrency();
  const std::size_t requested =
      argc > 2 ? parse_number(argv[2], hardware ? hardware : 4) : (hardware ? hardware : 4);
  const std::size_t want_threads = kernel == Kernel::kSerial ? 1 : requested;
  const std::size_t threads = std::min({want_threads, kMaxThreads, n});

  Matrix a(n), b(n), c(n);
  Matrix bt(kernel == Kernel::kTransposed ? n : 1);
  initialize(a, b);

  const auto start = std::chrono::steady_clock::now();
  if (kernel == Kernel::kTransposed) {
    transpose_b(b, bt);
  }
  std::vector<std::thread> workers;
  for (std::size_t t = 1; t < threads; ++t) {
    const std::size_t first = n * t / threads;
    const std::size_t last = n * (t + 1) / threads;
    workers.emplace_back([&, first, last] {
      run_kernel(kernel, a, b, c, bt, first, last);
    });
  }
  run_kernel(kernel, a, b, c, bt, 0, n / threads);
  for (auto& worker : workers) {
    worker.join();
  }
  const double elapsed = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - start).count();

  Value checksum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const Value* cr = c.row(i);
    for (std::size_t j = 0; j < n; ++j) {
      checksum += cr[j];
    }
  }
  std::printf("n=%zu threads=%zu kernel=%s elapsed=%.3f checksum=%.3f\n",
              n, threads, kernel_name(kernel), elapsed, checksum);
  return 0;
}
