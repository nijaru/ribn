// Isolated projection screen. No GGML allocator, graph, or backend enters Ribn.
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>
#include <gguf.h>

#ifdef RIBN_PREFILL_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
constexpr int tile = 8;
constexpr int max_rows = 256;
constexpr int reference_cols = 33;
constexpr size_t max_weight_elements = 128 * 1024 * 1024;

void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(what);
}

int integer(std::string_view s, int lo, int hi) {
    int n = 0;
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    require(ec == std::errc{} && end == s.data() + s.size() && lo <= n && n <= hi,
            "integer out of range");
    return n;
}

struct Shape {
    ggml_type type;
    int k, n;

    size_t elements() const {
        require(k > 0 && n > 0 && size_t(n) <= max_weight_elements / size_t(k),
                "projection exceeds component size limit");
        return size_t(k) * size_t(n);
    }

    size_t row_bytes() const {
        const auto * traits = ggml_get_type_traits(type);
        require(traits->to_float != nullptr && k % traits->blck_size == 0,
                "unsupported weight block layout");
        return ggml_row_size(type, k);
    }
};

constexpr std::array formats = {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS};

struct Fixture {
    Shape shape;
    std::vector<uint8_t> encoded;
    std::vector<float> input;
};

Fixture from_gguf(const char * model, const char * tensor, const char * activations, int m) {
    ggml_context * attributes = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
        gguf_init_from_file(model, {true, &attributes}), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> metadata(attributes, ggml_free);
    require(file && metadata, "could not read GGUF tensor metadata");
    auto * t = ggml_get_tensor(metadata.get(), tensor);
    const auto id = gguf_find_tensor(file.get(), tensor);
    require(id >= 0 && t && ggml_n_dims(t) == 2 && t->ne[0] <= 65536 && t->ne[1] <= 65536,
            "not a supported matrix tensor");
    require(std::find(formats.begin(), formats.end(), t->type) != formats.end(),
            "use Q4_K, Q5_K, Q8_0 or IQ4_XS weights");
    const Shape shape{t->type, int(t->ne[0]), int(t->ne[1])};
    shape.elements();
    const size_t bytes = shape.row_bytes() * size_t(shape.n);
    require(gguf_get_tensor_size(file.get(), id) == bytes, "GGUF matrix byte count mismatch");
    const auto data = gguf_get_data_offset(file.get());
    const auto offset = gguf_get_tensor_offset(file.get(), id);
    const size_t max_offset = std::numeric_limits<std::streamoff>::max();
    require(data <= max_offset && offset <= max_offset - data, "GGUF tensor offset overflow");
    Fixture result{shape, std::vector<uint8_t>(bytes), std::vector<float>(size_t(shape.k) * m)};
    std::ifstream weights(model, std::ios::binary);
    require(bool(weights.seekg(std::streamoff(data + offset))), "GGUF tensor seek failed");
    require(bool(weights.read(reinterpret_cast<char *>(result.encoded.data()), std::streamsize(bytes))),
            "short GGUF tensor read");
    std::ifstream x(activations, std::ios::binary | std::ios::ate);
    const auto row = std::streamsize(sizeof(float) * size_t(shape.k));
    const auto size = x.tellg();
    require(size >= row * m && size % row == 0, "activation file needs complete little-endian F32 rows");
    x.seekg(0);
    require(bool(x.read(reinterpret_cast<char *>(result.input.data()), row * m)), "short activation read");
    return result;
}

Fixture synthetic(std::string_view format, int k, int n, int m) {
    // Fixed nonuniform operands so a transposition or repeated output row fails.
    auto f = std::find_if(formats.begin(), formats.end(), [format](ggml_type type) {
        return ggml_type_name(type) == format;
    });
    require(f != formats.end(), "unknown synthetic format (case-sensitive GGML name)");
    const Shape shape{*f, k, n};
    const auto elements = shape.elements();
    const auto bytes = shape.row_bytes() * size_t(n);
    Fixture result{shape, std::vector<uint8_t>(bytes), std::vector<float>(size_t(k) * m)};
    std::vector<float> raw(elements);
    uint32_t state = 42;
    const auto sample = [&state] {
        state = state * 1664525u + 1013904223u;
        return float(int(state >> 16) - 32768) / 32768.f;
    };
    std::generate(raw.begin(), raw.end(), sample);
    std::generate(result.input.begin(), result.input.end(), sample);
    const std::vector<float> importance(k, 1.f);
    require(ggml_quantize_chunk(*f, raw.data(), result.encoded.data(), 0, n, k, importance.data()) == bytes,
            "synthetic encoding size mismatch");
    return result;
}

struct Arm {
    const char * name;
    ggml_cgraph * graph;
    std::vector<ggml_tensor *> outputs;
    std::vector<double> times;
};

struct Reference {
    std::vector<int> columns;
    std::vector<double> output;
};

Reference decode_and_reference(const Fixture & fixture, int m, std::vector<ggml_fp16_t> & dense) {
    const auto [type, k, n] = fixture.shape;
    Reference ref;
    for (int i = 0; i < std::min(n, reference_cols); ++i) {
        int col = n < reference_cols ? i : i * (n - 1) / (reference_cols - 1);
        ref.columns.push_back(col);
    }
    const auto stride = fixture.shape.row_bytes();
    const auto unpack = ggml_get_type_traits(type)->to_float;
    std::vector<float> decoded(k);
    require(std::all_of(fixture.input.begin(), fixture.input.end(), [](float x) { return std::isfinite(x); }),
            "nonfinite activation");
    for (int col = 0; col < n; ++col) {
        unpack(fixture.encoded.data() + size_t(col) * stride, decoded.data(), k);
        require(std::all_of(decoded.begin(), decoded.end(), [](float w) {
                    return std::isfinite(w) && std::abs(w) <= 65504.f;
                }), "decoded weight outside finite FP16 range");
        ggml_fp32_to_fp16_row(decoded.data(), dense.data() + size_t(col) * k, k);
        if (!std::binary_search(ref.columns.begin(), ref.columns.end(), col)) continue;
        for (int row = 0; row < m; ++row) {
            double sum = 0;
            for (int inner = 0; inner < k; ++inner) {
                sum += double(decoded[inner]) * double(fixture.input[size_t(row) * k + inner]);
            }
            ref.output.push_back(sum);
        }
    }
    return ref;
}

void report(const char * name, std::vector<double> & times, const std::vector<float> & y,
            const Reference & ref, int m, int n) {
    require(y.size() == size_t(m) * n && std::all_of(y.begin(), y.end(), [](float f) { return std::isfinite(f); }),
            "invalid projection output");
    double squared = 0, energy = 0, worst = 0;
    for (int row = 0; row < m; ++row) {
        double row_error = 0, row_energy = 0;
        for (size_t j = 0; j < ref.columns.size(); ++j) {
            const double expected = ref.output[j * m + row];
            const double delta = double(y[size_t(row) * n + ref.columns[j]]) - expected;
            row_error += delta * delta;
            row_energy += expected * expected;
        }
        require(row_energy > 0, "zero reference energy: relative error undefined");
        worst = std::max(worst, std::sqrt(row_error / row_energy));
        squared += row_error;
        energy += row_energy;
    }
    if (times.empty()) {
        std::printf("%s,,,,%.9g,%.9g\n", name, std::sqrt(squared / energy), worst);
        return;
    }
    std::sort(times.begin(), times.end());
    const auto count = times.size();
    const auto median = (times[(count - 1) / 2] + times[count / 2]) / 2;
    const auto p95 = times[(95 * count + 99) / 100 - 1];
    std::printf("%s,%.3f,%.3f,%.3f,%.9g,%.9g\n", name, times.front(), median, p95,
                std::sqrt(squared / energy), worst);
}

void report_backend(Arm & arm, const Reference & ref, int m, int n) {
    std::vector<float> y(size_t(m) * n);
    size_t offset = 0;
    for (const auto * output : arm.outputs) {
        const auto bytes = ggml_nbytes(output);
        require(bytes % sizeof(float) == 0 && bytes / sizeof(float) <= y.size() - offset,
                "backend output shape mismatch");
        ggml_backend_tensor_get(output, y.data() + offset, 0, bytes);
        offset += bytes / sizeof(float);
    }
    require(offset == y.size(), "backend output size mismatch");
    report(arm.name, arm.times, y, ref, m, n);
}

void run(ggml_backend_t backend, const Fixture & fixture, int m, int samples, const char * control) {
    const auto [type, k, n] = fixture.shape;
    std::vector<ggml_fp16_t> dense(fixture.shape.elements());
    const auto ref = decode_and_reference(fixture, m, dense);
    const auto tensors = size_t(5 + 2 * (m / tile));
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({tensors * ggml_tensor_overhead() + 3 * ggml_graph_overhead(), nullptr, true}), ggml_free);
    require(bool(ctx), "could not allocate GGML metadata");
    auto * w = ggml_new_tensor_2d(ctx.get(), type, k, n);
    auto * w_dense = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, k, n);
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, m);
    std::array arms = {
        Arm{"compact-tiled8", ggml_new_graph(ctx.get()), {}, {}},
        Arm{"compact-wide", ggml_new_graph(ctx.get()), {}, {}},
        Arm{"dense-f16-wide", ggml_new_graph(ctx.get()), {}, {}},
    };
    const auto append = [&](Arm & arm, ggml_tensor * weight, ggml_tensor * input) {
        auto * y = ggml_mul_mat(ctx.get(), weight, input);
        require(ggml_backend_supports_op(backend, y), "requested backend cannot execute a projection arm");
        ggml_build_forward_expand(arm.graph, y);
        arm.outputs.push_back(y);
    };
    for (int first = 0; first < m; first += tile) {
        append(arms[0], w, ggml_view_2d(ctx.get(), x, k, tile, x->nb[1], size_t(first) * x->nb[1]));
    }
    append(arms[1], w, x);
    append(arms[2], w_dense, x);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
    require(bool(buffer), "projection device buffers do not fit");
    ggml_backend_tensor_set(w, fixture.encoded.data(), 0, fixture.encoded.size());
    ggml_backend_tensor_set(w_dense, dense.data(), 0, dense.size() * sizeof(dense[0]));
    ggml_backend_tensor_set(x, fixture.input.data(), 0, fixture.input.size() * sizeof(float));
    const auto execute = [&](Arm & arm) {
#ifdef RIBN_PREFILL_NVTX
        nvtxRangePushA(arm.name);
#endif
        const auto start = std::chrono::steady_clock::now();
        const auto status = ggml_backend_graph_compute(backend, arm.graph);
        const auto elapsed = std::chrono::steady_clock::now() - start;
#ifdef RIBN_PREFILL_NVTX
        nvtxRangePop();
#endif
        require(status == GGML_STATUS_SUCCESS, "projection failed");
        return std::chrono::duration<double, std::micro>(elapsed).count();
    };
    for (int i = 0; i < 3; ++i) for (auto & arm : arms) (void) execute(arm);
    for (int i = 0; i < samples; ++i) {
        for (size_t j = 0; j < arms.size(); ++j) {
            auto & arm = arms[i % 2 == 0 ? j : arms.size() - 1 - j];
            arm.times.push_back(execute(arm));
        }
    }
    std::printf("# backend=%s type=%s k=%d n=%d m=%d samples=%d ref_cols=%zu encoded_bytes=%zu dense_bytes=%zu shared_buffer_bytes=%zu\n",
                ggml_backend_name(backend), ggml_type_name(type), k, n, m, samples, ref.columns.size(),
                fixture.encoded.size(), dense.size() * sizeof(dense[0]), ggml_backend_buffer_get_size(buffer.get()));
    std::puts("path,min_us,median_us,p95_us,sampled_relative_l2,worst_row_sampled_relative_l2");
    for (auto & arm : arms) report_backend(arm, ref, m, n);
    if (control) {
        std::vector<float> y(size_t(m) * n);
        std::ifstream file(control, std::ios::binary | std::ios::ate);
        const auto bytes = std::streamsize(y.size() * sizeof(float));
        require(file.tellg() == bytes, "Ribn control output byte count mismatch");
        file.seekg(0);
        require(bool(file.read(reinterpret_cast<char *>(y.data()), bytes)), "short Ribn control read");
        std::vector<double> no_times;
        report("ribn-warp-tiled8", no_times, y, ref, m, n);
    }
}
} // namespace

int main(int argc, char ** argv) try {
    require(argc == 7 || argc == 8,
            "usage: prefill-matmul BACKEND ROWS SAMPLES GGUF TENSOR ACTIVATIONS.f32 [CONTROL.f32]\n"
            "   or: prefill-matmul BACKEND ROWS SAMPLES --synthetic TYPE K N");
    const int m = integer(argv[2], tile, max_rows);
    require(m % tile == 0, "ROWS must be a multiple of eight");
    const int samples = integer(argv[3], 2, 1000);
    const uint16_t host = 1;
    require(*reinterpret_cast<const unsigned char *>(&host) == 1, "little-endian host required");
    const bool generated = std::string_view(argv[4]) == "--synthetic";
    require(!generated || argc == 8, "synthetic mode requires TYPE K N");
    const Fixture fixture = generated ?
        synthetic(argv[5], integer(argv[6], 1, 65536), integer(argv[7], 2, 65536), m) :
        from_gguf(argv[4], argv[5], argv[6], m);
    ggml_backend_load_all();
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
        ggml_backend_init_by_name(argv[1], nullptr), ggml_backend_free);
    require(bool(backend), "requested backend not found (no fallback)");
    std::printf("# input=%s\n", generated ? "synthetic" : argv[5]);
    run(backend.get(), fixture, m, samples, argc == 8 && !generated ? argv[7] : nullptr);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
