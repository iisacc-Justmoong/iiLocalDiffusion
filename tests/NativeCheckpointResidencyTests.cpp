#include <core/util.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>
#include <gguf.h>
#include <model_manager.h>
#include <stable-diffusion.h>
#if IILD_RESIDENCY_TEST_METAL
#include <ggml-metal.h>
#include "NativeCheckpointReadAudit.h"
#include <fcntl.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

namespace {
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
constexpr const char* tensorName = "model.diffusion_model.regression.weight";
constexpr int columns = 32;
constexpr int rows = 64;

// These files are disposable test inputs in the runner's private resource
// workspace. The Q8 blocks have an FP16 scale of one and 32 signed values of
// one, making each matrix multiplication output exactly 32 on every backend.
bool writeFixture(const std::filesystem::path& path, bool quantized) {
    if (!quantized) {
        std::string header = std::string("{\"") + tensorName +
            "\":{\"dtype\":\"F32\",\"shape\":[64,32],\"data_offsets\":[0,8192]}}";
        while ((8 + header.size()) % 32 != 20) header.push_back(' ');
        const auto size = static_cast<std::uint64_t>(header.size());
        std::array<char, 8> prefix{};
        for (unsigned i = 0; i < prefix.size(); ++i) prefix[i] = static_cast<char>((size >> (8 * i)) & 0xff);
        const std::vector<float> values(columns * rows, 1.0f);
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(prefix.data(), static_cast<std::streamsize>(prefix.size()));
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
        return bool(out);
    }
    Context context(ggml_init({ggml_tensor_overhead(), nullptr, true}), ggml_free);
    if (!context) return false;
    auto* tensor = ggml_new_tensor_2d(context.get(), GGML_TYPE_Q8_0, columns, rows);
    ggml_set_name(tensor, tensorName);
    std::vector<std::uint8_t> values(ggml_nbytes(tensor), 1);
    const auto blockBytes = ggml_type_size(GGML_TYPE_Q8_0);
    if (blockBytes != 34 || values.size() != blockBytes * rows) return false;
    for (std::size_t offset = 0; offset < values.size(); offset += blockBytes) {
        values[offset] = 0x00;
        values[offset + 1] = 0x3c;
    }
    tensor->data = values.data();
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), gguf_free);
    if (!file) return false;
    gguf_add_tensor(file.get(), tensor);
    return gguf_write_to_file(file.get(), path.string().c_str(), false);
}

enum class Outcome { preserved, changed, sourceAliasMismatch, setupFailed };

#if IILD_RESIDENCY_TEST_METAL
// Prove that each interposed API is actually observed in this executable;
// otherwise a loader regression might pass merely because dyld ignored the
// audit library. All accesses below address only this test's disposable file.
bool verifyReadAudit(const std::filesystem::path& path) {
    if (!iildCheckpointAuditBegin(path.c_str())) return false;
    struct EndAudit { ~EndAudit() { iildCheckpointAuditEnd(); } } end;
    std::size_t previous = iildCheckpointAuditCount();
    const auto saw = [&](const char* operation) {
        const auto current = iildCheckpointAuditCount();
        const bool observed = current > previous;
        previous = current;
        if (!observed) std::cerr << "Checkpoint I/O audit missed " << operation << '\n';
        return observed;
    };
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    bool observed = saw("open");
    char byte{};
    observed = (::read(fd, &byte, 1) == 1 && saw("read")) && observed;
    observed = (::pread(fd, &byte, 1, 0) == 1 && saw("pread")) && observed;
    void* mapping = ::mmap(nullptr, 16, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapping == MAP_FAILED) observed = false;
    else { observed = saw("mmap") && observed; ::munmap(mapping, 16); }
    ::close(fd);
    FILE* stream = ::fopen(path.c_str(), "rb");
    if (!stream) return false;
    observed = saw("fopen") && observed;
    observed = (::fread(&byte, 1, 1, stream) == 1 && saw("fread")) && observed;
    ::fclose(stream);
    return observed;
}

struct CheckpointAudit {
    explicit CheckpointAudit(const std::filesystem::path& path) : ready(iildCheckpointAuditBegin(path.c_str())) {}
    ~CheckpointAudit() { iildCheckpointAuditEnd(); }
    const bool ready;
};
#endif

// A generation owns its manager and graph until all 52 base and 18 refinement
// steps finish. The source is replaced only after an actual successful preload
// and execution. Every step explicitly evicts the compute copy so the next
// preparation must use the retained source, even when the GPU cache is warm.
// The file-backed control must observe the poisoned source; otherwise this
// test is unable to detect the very regression it is intended to prevent.
Outcome exercise(const std::filesystem::path& path, ggml_backend_t backend, bool quantized, bool resident,
                 bool forceSeparateWeights = false, ggml_backend_t paramsBackend = nullptr) {
    if (!writeFixture(path, quantized)) return Outcome::setupFailed;
    Context context(ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true}), ggml_free);
    if (!context) return Outcome::setupFailed;
    auto* weight = ggml_new_tensor_2d(context.get(), quantized ? GGML_TYPE_Q8_0 : GGML_TYPE_F32, columns, rows);
    ggml_set_name(weight, tensorName);
    ModelManager manager;
    manager.set_n_threads(1);
    // The separate-weight control retains anonymous input but disables the
    // import optimization; only the shared-Metal alias check should reject it.
    manager.set_enable_mmap(!forceSeparateWeights);
    manager.set_writable_mmap(false);
    manager.set_prefetch_disabled(true);
    manager.loader().set_resident_memory(resident);
    if (!paramsBackend) paramsBackend = backend;
    const bool staged = paramsBackend != backend;
    if (!manager.loader().init_from_file(path.string()) ||
        !manager.register_param_tensors("checkpoint regression fixture", {{tensorName, weight}},
            staged ? ModelManager::ResidencyMode::ParamBackend : ModelManager::ResidencyMode::Disk,
            backend, paramsBackend) || !manager.prepare_params({weight}))
        return Outcome::setupFailed;

    // Inspect the manager's actual source, not another file mapping. An
    // anonymous source must be the same retained allocation returned by the
    // runtime's resident loader, including the unaligned Safetensors case.
    auto* inspected = ggml_new_tensor_2d(context.get(), quantized ? GGML_TYPE_Q8_0 : GGML_TYPE_F32, columns, rows);
    std::map<std::string, ggml_tensor*> requested{{tensorName, inspected}};
    auto sourceMapping = manager.loader().mmap_tensors(requested, {}, false);
    if (sourceMapping.size() != 1 || !sourceMapping.front().mmapped) {
        std::cerr << "Cannot inspect the model manager's source mapping\n"; return Outcome::setupFailed;
    }
    if (resident) {
        auto retained = MmapWrapper::create(path.string(), false, true, quantized ? 0 : 12);
        if (!retained || retained->data() != sourceMapping.front().mmapped->data()) {
            std::cerr << "Model manager did not use the retained anonymous source\n";
            return Outcome::changed;
        }
    }
    const auto aliasesSource = [&] {
        const auto& source = sourceMapping.front().mmapped;
        const auto begin = reinterpret_cast<std::uintptr_t>(source->data());
        const auto address = reinterpret_cast<std::uintptr_t>(weight->data);
        return weight->buffer && address >= begin && address - begin <= source->size() &&
            ggml_nbytes(weight) <= source->size() - (address - begin);
    };
    // A mixed-backend parameter must be usable by the compute backend. This
    // accepts both staging and a future compatible direct-import path.
    const auto usableByCompute = [&] {
        return weight->buffer && weight->data &&
            ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(weight->buffer));
    };
    if (staged && !usableByCompute()) return Outcome::setupFailed;
#if IILD_RESIDENCY_TEST_METAL
    // Q8 as well as F32 weights must use the retained bytes directly on shared
    // Metal. A second GPU allocation can pass the numerical and no-reread
    // checks yet double model memory under pressure. Check initial preparation
    // and every preparation after the compute weight has been evicted.
    const bool requireSourceAlias = resident && !staged && ggml_backend_metal_uses_shared_buffers(backend);
    if (requireSourceAlias && !aliasesSource()) {
        std::cerr << "Shared Metal weight did not alias its anonymous "
                  << (quantized ? "Q8" : "F32") << " checkpoint\n";
        return Outcome::sourceAliasMismatch;
    }
#endif

    auto* input = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, columns, 1);
    auto* output = ggml_mul_mat(context.get(), weight, input);
    Buffer buffers(ggml_backend_alloc_ctx_tensors(context.get(), backend), ggml_backend_buffer_free);
    if (!buffers) return Outcome::setupFailed;
    const std::array<float, columns> inputValues = [] { std::array<float, columns> v{}; v.fill(1.0f); return v; }();
    ggml_backend_tensor_set(input, inputValues.data(), 0, sizeof(inputValues));
    auto* graph = ggml_new_graph_custom(context.get(), 16, false);
    ggml_build_forward_expand(graph, output);
    const auto compute = [&]() {
        std::vector<std::uint8_t> weightBytes(ggml_nbytes(weight));
        ggml_backend_tensor_get(weight, weightBytes.data(), 0, weightBytes.size());
        if (quantized) {
            if (weightBytes.size() < 3 || weightBytes[0] != 0 || weightBytes[1] != 0x3c || weightBytes[2] != 1)
                return false;
        } else {
            float first = 0;
            std::memcpy(&first, weightBytes.data(), sizeof(first));
            if (first != 1.0f) return false;
        }
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
        std::array<float, rows> result{};
        ggml_backend_tensor_get(output, result.data(), 0, sizeof(result));
        return std::all_of(result.begin(), result.end(), [](float value) { return std::abs(value - float(columns)) < 0.05f; });
    };
    if (!compute()) return Outcome::setupFailed;
    manager.release_compute_backend_params({weight});

    // Preserve the file size and inode but replace every byte with zeros. This
    // invalidates both pread and file-backed mmap sources without relying on OS
    // cache eviction, and avoids a SIGBUS when a broken loader touches a page.
    auto diskControl = MmapWrapper::create(path.string(), false, false);
    const auto bytes = std::filesystem::file_size(path);
    if (!diskControl || bytes < 16) return Outcome::setupFailed;
    std::filesystem::resize_file(path, 0);
    std::filesystem::resize_file(path, bytes);
    std::array<std::uint8_t, 16> poisoned{};
    poisoned.fill(0xff);
    if (!diskControl->copy_data(poisoned.data(), poisoned.size(), 0) ||
        !std::all_of(poisoned.begin(), poisoned.end(), [](auto value) { return value == 0; }))
        return Outcome::setupFailed;
#if defined(__unix__) || defined(__APPLE__)
    if (!resident) {
        const auto& mapped = sourceMapping.front().mmapped;
        // Replacing only the test process's source mapping eliminates stale
        // private pages that macOS may retain even after file truncation.
        // Any cached GPU staging is evicted independently below.
        auto* replacement = ::mmap(mapped->writable_data(), mapped->size(), PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
        if (replacement == MAP_FAILED || replacement != mapped->writable_data()) {
            std::perror("Cannot replace file-backed control mapping"); return Outcome::setupFailed;
        }
        if (!std::all_of(mapped->data(), mapped->data() + 16, [](auto value) { return value == 0; })) {
            std::cerr << "File-backed control mapping still has the original header after discard\n";
            return Outcome::setupFailed;
        }
    }
#endif

#if IILD_RESIDENCY_TEST_METAL
    // Result checks also detect page-fault access to an old file mapping.
    // This audit additionally catches redundant explicit file I/O even when
    // the computation continues using the correct anonymous source.
    if (resident && !verifyReadAudit(path)) return Outcome::setupFailed;
    std::unique_ptr<CheckpointAudit> audit;
    if (resident) {
        audit = std::make_unique<CheckpointAudit>(path);
        if (!audit->ready) return Outcome::setupFailed;
    }
#endif
    for (int step = 0; step < 52 + 18; ++step) {
        manager.evict_compute_backend_params({weight});
        // Disk residency releases the whole buffer. Mixed CPU/Metal residency
        // releases the staging copy and returns to the retained CPU source.
        if (staged ? !aliasesSource() : (weight->buffer || weight->data)) return Outcome::setupFailed;
        if (!manager.prepare_params({weight})) return Outcome::changed;
        if (staged && !usableByCompute()) return Outcome::setupFailed;
#if IILD_RESIDENCY_TEST_METAL
        if (requireSourceAlias && !aliasesSource()) {
            std::cerr << "Evicted shared Metal weight lost its resident source alias\n";
            return Outcome::sourceAliasMismatch;
        }
#endif
        const bool correct = compute();
        manager.release_compute_backend_params({weight});
        if (!correct) return Outcome::changed;
    }
#if IILD_RESIDENCY_TEST_METAL
    if (resident && iildCheckpointAuditCount() != 0) {
        std::cerr << "Resident generation reopened or read the source checkpoint: "
                  << iildCheckpointAuditCount() << " access(es)\n";
        return Outcome::changed;
    }
#endif
    return Outcome::preserved;
}
} // namespace

// The only input is an isolated resource directory and an explicit backend.
// The test never opens an installed or user-supplied checkpoint.
int main(int argc, char** argv) {
    if (argc != 3) return 1;
    const std::filesystem::path root(argv[1]);
    std::filesystem::create_directories(root);
    Backend backend(nullptr, ggml_backend_free);
    const std::string kind(argv[2]);
    if (kind == "cpu") backend.reset(ggml_backend_cpu_init());
#if IILD_RESIDENCY_TEST_METAL
    else if (kind == "metal") backend.reset(ggml_backend_metal_init());
#endif
    if (!backend) { std::cerr << "Requested test backend is unavailable: " << kind << '\n'; return 2; }
#if IILD_RESIDENCY_TEST_METAL
    Backend cpuParameters(nullptr, ggml_backend_free);
    if (kind == "metal") {
        cpuParameters.reset(ggml_backend_cpu_init());
        if (!cpuParameters) { std::cerr << "CPU parameter backend is unavailable\n"; return 2; }
    }
#endif
    try {
        for (const bool q8 : {false, true}) {
            const auto extension = q8 ? ".gguf" : ".safetensors";
            const auto negative = root / (std::string("file-backed-control") + extension);
            const auto resident = root / (std::string("anonymous-model") + extension);
            const auto control = exercise(negative, backend.get(), q8, false);
            if (control != Outcome::changed) {
                std::cerr << "File-backed control did not detect replaced " << extension << " weights; outcome="
                          << static_cast<int>(control) << '\n'; return 3;
            }
#if IILD_RESIDENCY_TEST_METAL
            if (ggml_backend_metal_uses_shared_buffers(backend.get())) {
                const auto copied = root / (std::string("separate-weight-control") + extension);
                if (exercise(copied, backend.get(), q8, true, true) != Outcome::sourceAliasMismatch) {
                    std::cerr << "Shared Metal control did not reject a separate " << extension << " weight copy\n";
                    return 6;
                }
            }
#endif
            if (exercise(resident, backend.get(), q8, true) != Outcome::preserved) {
                std::cerr << "Resident " << extension << " weights required the checkpoint during repeated steps\n"; return 4;
            }
#if IILD_RESIDENCY_TEST_METAL
            if (cpuParameters) {
                const auto mixedControl = root / (std::string("cpu-metal-file-control") + extension);
                const auto mixedResident = root / (std::string("cpu-metal-resident") + extension);
                if (exercise(mixedControl, backend.get(), q8, false, false, cpuParameters.get()) != Outcome::changed) {
                    std::cerr << "CPU/Metal file-backed control did not detect replaced " << extension << " weights\n";
                    return 7;
                }
                if (exercise(mixedResident, backend.get(), q8, true, false, cpuParameters.get()) != Outcome::preserved) {
                    std::cerr << "CPU/Metal resident " << extension << " weights required the checkpoint\n";
                    return 8;
                }
            }
#endif
            sd_release_resident_model_memory();
        }
    } catch (const std::exception& error) {
        std::cerr << "Checkpoint residency fixture failed: " << error.what() << '\n'; return 5;
    }
    std::cout << "Original and Q8 sources stayed independent of checkpoint files across 52 + 18 evicted steps; file-backed controls detected replacement.\n";
}
