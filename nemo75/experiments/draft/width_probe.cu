// Standalone SM75 feasibility probe. No model or live service buffers are used.
#include "../../sm75.cu"
#include <algorithm>
#include <cstring>
#include <random>
namespace probe {
using namespace verify75;
constexpr int stride = parallel_select::N;
constexpr int max_cut = 196608;
half **tables[2];
int *position[2];
template <class A> A *alloc(size_t size) {
  A *p;
  CK(cudaMalloc(&p, size * sizeof(A)));
  return p;
}
template <class A> void put(A *ptr, const A *data, size_t count) {
  CK(cudaMemcpy(ptr, data, count * sizeof(A), cudaMemcpyHostToDevice));
}
template <class F>
void measure(int d, const char *kernel, int width, int length, int mode, F f,
             float *data, std::vector<float> &base, int repeats = 12) {
  use(d);
  auto s = main_s[d];
  CK(cudaMemsetAsync(data, 0, base.size() * sizeof(float), s));
  CK(cudaStreamSynchronize(s));
  cudaGraph_t graph;
  cudaGraphExec_t executable;
  CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  f();
  CK(cudaStreamEndCapture(s, &graph));
  CK(cudaGraphInstantiate(&executable, graph, 0));
  CK(cudaGraphDestroy(graph));
  CK(cudaGraphLaunch(executable, s));
  CK(cudaStreamSynchronize(s));
  std::vector<float> out(base.size());
  CK(cudaMemcpy(out.data(), data, out.size() * sizeof(float),
                cudaMemcpyDeviceToHost));
  if (mode == 0)
    base = out;
  else if (memcmp(out.data(), base.data(), base.size() * sizeof(float)))
    throw std::runtime_error("bit mismatch");
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  std::vector<float> samples;
  for (int t = 0; t < 7; t++) {
    CK(cudaEventRecord(a, s));
    for (int j = 0; j < repeats; j++)
      CK(cudaGraphLaunch(executable, s));
    CK(cudaEventRecord(b, s));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    samples.push_back(1000 * ms / repeats);
  }
  std::sort(samples.begin(), samples.end());
  printf("%s,%d,%d,%d,%d,%.3f,%.3f,%.3f\n", kernel, d, width, length, mode,
         samples[3], samples[1], samples[5]);
  fflush(stdout);
  CK(cudaGraphExecDestroy(executable));
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
}
template <int W> void index_test(int d, int n) {
  auto u = multi[d];
  std::vector<float> base(W * stride);
  put(position[d], &n, 1);
  auto s = main_s[d];
  measure(
      d, "index", W, n, 0,
      [&]() {
        score_multi<<<dim3(512, W), 128, 0, s>>>(u, tables[d], position[d]);
      },
      u->scores, base);
  for (int cut : {0, 98304, 131072, 163840, max_cut}) {
    part[0] = {tables[1 - d], cut};
    measure(
        d, "index", W, n, cut ? cut : 1,
        [&]() { distributed<W>(u, tables[d], position[d], d, 0); }, u->scores,
        base);
  }
}
template <int W, int K, int lanes = 32, bool activate = false>
void dense_test(int d, int n, compact75::Word *w, float *x, float *y,
                const char *label) {
  auto s = main_s[d];
  std::vector<float> base(n * W);
  measure(
      d, label, W, n, 0,
      [&]() {
        compact75::gemv<W, K, activate, lanes, 1>
            <<<n / (128 / lanes), 128, 0, s>>>(w, x, y, n);
      },
      y, base, 40);
  measure(
      d, label, W, n, 2,
      [&]() {
        compact75::gemv<W, K, activate, lanes, 2>
            <<<n / (256 / lanes), 128, 0, s>>>(w, x, y, n);
      },
      y, base, 40);
}
template <int W> void dense(int d, compact75::Word *w, float *x, float *y) {
  dense_test<W, 3072>(d, 9264, w, x, y, "recurrent_qkv");
  dense_test<W, 1536>(d, 1536, w, x, y, "recurrent_o");
  dense_test<W, 3072>(d, 2304, w, x, y, "attention_qkv");
  dense_test<W, 4096>(d, 1536, w, x, y, "attention_o");
  dense_test<W, 3072, 32, true>(d, 2048, w, x, y, "ffn_in");
  dense_test<W, 2048, 16>(d, 3072, w, x, y, "ffn_out");
  dense_test<W, 3072, 32, true>(d, 6144, w, x, y, "large_in");
  dense_test<W, 6144, 16>(d, 3072, w, x, y, "large_out");
  dense_test<W, 3072>(d, 16384, w, x, y, "head_slice");
}
void run() {
  std::mt19937 rng(75);
  std::uniform_real_distribution<float> f(-1, 1);
  std::vector<half> keys(stride * 128);
  for (auto &k : keys)
    k = __float2half(f(rng));
  std::vector<float> q(512 * 6), kw(132 * 6), x(6144 * 6);
  for (auto v : {&q, &kw, &x})
    for (auto &k : *v)
      k = f(rng);
  std::vector<unsigned> packed(16384 * 3072 / 256 * 104);
  for (auto &k : packed)
    k = rng() & 0x77777777u;
  for (int d : {0, 1}) {
    use(d);
    size_t free, total;
    CK(cudaMemGetInfo(&free, &total));
    if (free < 800ull * 1024 * 1024)
      throw std::runtime_error("insufficient free VRAM for probe");
    CK(cudaDeviceEnablePeerAccess(1 - d, 0));
    CK(cudaStreamCreateWithFlags(&main_s[d], cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&handoff[d], cudaEventDisableTiming));
    multi[d] = alloc<Multi>(1);
    auto k = alloc<half>(keys.size());
    put(k, keys.data(), keys.size());
    half *ptrs[2] = {nullptr, k};
    tables[d] = alloc<half *>(2);
    put(tables[d], ptrs, 2);
    position[d] = alloc<int>(1);
    put(multi[d]->q, q.data(), q.size());
    put(multi[d]->kw, kw.data(), kw.size());
  }
  printf("kernel,device,width,n,mode,median_us,low_us,high_us\n");
  for (int d : {0, 1}) {
    use(d);
    for (int n : {520193, 524282}) {
      index_test<2>(d, n);
      index_test<3>(d, n);
      index_test<4>(d, n);
      index_test<5>(d, n);
      index_test<6>(d, n);
    }
    auto w = alloc<unsigned>(packed.size());
    auto in = alloc<float>(x.size()), out = alloc<float>(6 * 16384);
    put(w, packed.data(), packed.size());
    put(in, x.data(), x.size());
    dense<2>(d, w, in, out);
    dense<3>(d, w, in, out);
    dense<4>(d, w, in, out);
    dense<5>(d, w, in, out);
    dense<6>(d, w, in, out);
  }
}
} // namespace probe
int main() { probe::run(); }
