#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml-metal.h>
#include <gguf.h>
#include <model_manager.h>
#include <stable-diffusion.h>
#include <core/ggml_runner.h>
#include <core/util.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

namespace {
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
constexpr auto tensorName = "model.diffusion_model.net.test.weight";
constexpr auto secondName = "model.diffusion_model.net.test2.weight";
constexpr int elements = 17 * 1024 * 1024 / sizeof(float) + 128;

struct TrackingManager : ModelManager {
    ggml_tensor *first = nullptr, *second = nullptr;
    int batches = 0, peakResident = 0, attempts = 0, failAtAttempt = 0;
    bool cancelAfterBatch = false, cancelRequested = false;
    bool prepare_params(const std::vector<ggml_tensor*>& tensors) override {
        if (!tensors.empty() && ++attempts == failAtAttempt) return false;
        const bool prepared = ModelManager::prepare_params(tensors);
        if (prepared && !tensors.empty()) {
            ++batches;
            peakResident = std::max(peakResident, int(first->buffer != nullptr) + int(second->buffer != nullptr));
        }
        return prepared;
    }
    void release_compute_backend_params(const std::vector<ggml_tensor*>& tensors) override {
        ModelManager::release_compute_backend_params(tensors);
        if (cancelAfterBatch && !tensors.empty()) cancelRequested = true;
    }
};

struct SegmentedCpuProbe : GGMLRunner {
    ggml_tensor *first, *second;
    SegmentedCpuProbe(ggml_backend_t cpu, const std::shared_ptr<TrackingManager>& manager)
        : GGMLRunner(cpu, manager) {
        first = ggml_new_tensor_1d(params_ctx, GGML_TYPE_F32, elements);
        second = ggml_new_tensor_1d(params_ctx, GGML_TYPE_F32, elements);
        ggml_set_name(first, tensorName); ggml_set_name(second, secondName);
        manager->first = first; manager->second = second;
    }
    std::string get_desc() override { return "segmented cpu fixture"; }
    std::optional<sd::Tensor<float>> run() {
        return compute([&] {
            auto* intermediate = ggml_scale(compute_ctx, first, 2.0f);
            sd::ggml_graph_cut::mark_graph_cut(intermediate, "fixture.first", "output");
            auto* output = ggml_add(compute_ctx, intermediate, second);
            sd::ggml_graph_cut::mark_graph_cut(output, "fixture.second", "output");
            auto* graph = new_graph_custom(32);
            ggml_build_forward_expand(graph, output);
            return graph;
        }, 1);
    }
};

bool checkCpuSegmentStreaming(const std::filesystem::path& path, ggml_backend_t cpu, bool diskBacked = true, bool force = false) {
    auto manager = std::make_shared<TrackingManager>();
    manager->set_n_threads(1); manager->set_enable_mmap(true); manager->set_writable_mmap(false);
    manager->set_prefetch_disabled(force);
    SegmentedCpuProbe probe(cpu, manager);
    // Destroy the manager while the runner's parameter tensors are still alive.
    struct ManagerCleanup {
        std::shared_ptr<TrackingManager>& manager;
        ~ManagerCleanup() { manager.reset(); }
    } cleanup{manager};
    if (!manager->loader().init_from_file(path.string()) ||
        !manager->register_param_tensors("cpu segmented fixture", {{tensorName, probe.first}, {secondName, probe.second}},
                                        diskBacked ? ModelManager::ResidencyMode::Disk : ModelManager::ResidencyMode::ParamBackend,
                                        cpu, cpu)) return false;
    for (int pass = 0; pass < 2; ++pass) {
        const auto output = probe.run();
        if (!output || output->numel() != elements) {
            std::cerr << "CPU fixture did not return the expected output, disk=" << diskBacked << " pass=" << pass << '\n';
            return false;
        }
        for (int i = 0; i < elements; ++i)
            if (output->data()[i] != 3.0f * (i + 1)) {
                std::cerr << "CPU fixture returned an incorrect output at " << i << ", disk=" << diskBacked << " pass=" << pass << '\n';
                return false;
            }
    }
    if (!diskBacked) {
        if (manager->batches != 2 || manager->peakResident != 2) {
            std::cerr << "Resident CPU weights must retain their non-streaming behavior\n";
            return false;
        }
        return true;
    }
    if (manager->batches < 4 || manager->peakResident > 1) {
        std::cerr << "CPU disk-backed graph did not stream one weight segment at a time: batches="
                  << manager->batches << " peak=" << manager->peakResident << '\n';
        return false;
    }
    manager->failAtAttempt = manager->attempts + 2;
    if (probe.run() || probe.first->buffer || probe.second->buffer) {
        std::cerr << "Failed segment left CPU weights resident\n";
        return false;
    }
    manager->failAtAttempt = 0;
    const auto retry = probe.run();
    if (!retry || retry->numel() != elements || retry->data()[0] != 3.0f || manager->peakResident > 1) {
        std::cerr << "CPU weight streaming did not recover after a failed segment\n";
        return false;
    }
    manager->cancelAfterBatch = true; manager->cancelRequested = false;
    sd_set_abort_callback([](void* data) { return *static_cast<bool*>(data); }, &manager->cancelRequested);
    const auto cancelled = probe.run();
    sd_set_abort_callback(nullptr, nullptr);
    manager->cancelAfterBatch = false;
    if (cancelled || !manager->cancelRequested || probe.first->buffer || probe.second->buffer || !probe.run()) {
        std::cerr << "CPU segment cancellation did not release weights or recover\n";
        return false;
    }
    return true;
}

bool check(const std::filesystem::path &path, ggml_backend_t compute, ggml_backend_t storage,
           ModelManager::ResidencyMode mode = ModelManager::ResidencyMode::ParamBackend, bool resident = false,
           bool expectResidentAlias = false, std::size_t sourceSkew = 0) {
    Context context(ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false),
                              nullptr, true}), ggml_free);
    auto *weight = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, elements);
    ggml_set_name(weight, tensorName);
    ModelManager manager;
    manager.set_n_threads(1);
    manager.set_enable_mmap(true);
    manager.set_writable_mmap(false);
    manager.loader().set_resident_memory(resident);
    if (!manager.loader().init_from_file(path.string())
        || !manager.register_param_tensors("fixture", {{tensorName, weight}},
            mode, compute, storage)
        || !manager.prepare_params({weight})) return false;
    // Shared Metal must address the retained anonymous source itself, not a
    // second allocation holding the same bytes. A private backend must retain
    // the existing copy path. The source outlives both graph and buffer.
    std::unique_ptr<MmapWrapper> source;
    const auto aliasesSource = [&] {
        if (!source) return false;
        const auto begin = reinterpret_cast<std::uintptr_t>(source->data());
        const auto pointer = reinterpret_cast<std::uintptr_t>(weight->data);
        return pointer >= begin && pointer - begin <= source->size()
            && ggml_nbytes(weight) <= source->size() - (pointer - begin);
    };
    if (resident) {
        source = MmapWrapper::create(path.string(), false, true, sourceSkew);
        if (!source || aliasesSource() != expectResidentAlias) {
            std::cerr << "Unexpected shared Metal resident-source alias\n";
            return false;
        }
    }
    if (!weight->buffer || !ggml_backend_dev_supports_buft(ggml_backend_get_device(compute),
                                                          ggml_backend_buffer_get_type(weight->buffer))) {
        std::cerr << "Mapped weight buffer is incompatible with " << ggml_backend_name(compute) << '\n';
        return false;
    }
    auto *output = ggml_scale(context.get(), weight, 2.0f);
    Buffer buffer(ggml_backend_alloc_ctx_tensors(context.get(), compute), ggml_backend_buffer_free);
    if (!buffer) return false;
    auto *graph = ggml_new_graph_custom(context.get(), 16, false);
    ggml_build_forward_expand(graph, output);
    if (ggml_backend_graph_compute(compute, graph) != GGML_STATUS_SUCCESS) return false;
    std::vector<float> values(elements);
    ggml_backend_tensor_get(output, values.data(), 0, values.size() * sizeof(float));
    for (int i = 0; i < elements; ++i)
        if (values[i] != 2.0f * (i + 1)) return false;
    manager.release_compute_backend_params({weight});
    if (resident) {
        // This file is a generated fixture. Remove the backing source to prove
        // that every later segment gets its exact weights from anonymous memory.
        std::filesystem::remove(path);
        for (int pass = 0; pass < 2; ++pass) {
            manager.evict_compute_backend_params({weight});
            if (!manager.prepare_params({weight})
                || aliasesSource() != expectResidentAlias
                || ggml_backend_graph_compute(compute, graph) != GGML_STATUS_SUCCESS) return false;
            ggml_backend_tensor_get(output, values.data(), 0, values.size() * sizeof(float));
            for (int i = 0; i < elements; ++i)
                if (values[i] != 2.0f * (i + 1)) return false;
            manager.release_compute_backend_params({weight});
        }
    }
    return true;
}
bool checkCancelledStaging(const std::filesystem::path& path, ggml_backend_t compute, ggml_backend_t storage) {
    Context context(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    auto* first = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, elements);
    auto* second = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, elements);
    ggml_set_name(first, tensorName); ggml_set_name(second, secondName);
    ModelManager manager;
    manager.set_n_threads(1);
    manager.set_enable_mmap(true);
    manager.set_writable_mmap(false);
    if (!manager.loader().init_from_file(path.string())
        || !manager.register_param_tensors("cancel fixture", {{tensorName, first}, {secondName, second}},
            ModelManager::ResidencyMode::ParamBackend, compute, storage)
        || !manager.load_all_params_eagerly()) return false;
    // Each tensor spans three read chunks. Abort after the first tensor has
    // swapped into Metal storage; retry must recover both mapped originals.
    int calls = 0;
    sd_set_abort_callback([](void* data) { return ++*static_cast<int*>(data) > 3; }, &calls);
    const bool unexpectedlyPrepared = manager.prepare_params({first, second});
    sd_set_abort_callback(nullptr, nullptr);
    if (unexpectedlyPrepared || calls != 4 || !manager.prepare_params({first, second})) return false;
    std::vector<float> values(elements);
    for (auto* tensor : {first, second}) {
        ggml_backend_tensor_get(tensor, values.data(), 0, values.size() * sizeof(float));
        for (int i = 0; i < elements; ++i) if (values[i] != float(i + 1)) return false;
    }
    manager.release_compute_backend_params({first, second});
    return true;
}

// Different residency contracts must not share a release block: evicting a
// disk-mode tensor must leave its parameter-resident neighbor usable. Both
// inputs are immutable aliases of the same explicitly retained source owner.
bool checkMixedResidentLifetimes(const std::filesystem::path& path, ggml_backend_t metal) {
    Context context(ggml_init({4 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    auto* transient = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, elements);
    auto* retained = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, elements);
    ggml_set_name(transient, tensorName);
    ggml_set_name(retained, secondName);
    ModelManager manager;
    manager.set_n_threads(1);
    manager.set_enable_mmap(true);
    manager.set_writable_mmap(false);
    manager.loader().set_resident_memory(true);
    if (!manager.loader().init_from_file(path.string()) ||
        !manager.register_param_tensors("transient fixture", {{tensorName, transient}},
            ModelManager::ResidencyMode::Disk, metal, metal) ||
        !manager.register_param_tensors("retained fixture", {{secondName, retained}},
            ModelManager::ResidencyMode::ParamBackend, metal, metal) ||
        !manager.prepare_params({transient, retained})) return false;
    auto source = MmapWrapper::create(path.string(), false, true);
    const auto aliases = [&](const ggml_tensor* tensor) {
        const auto begin = reinterpret_cast<std::uintptr_t>(source->data());
        const auto address = reinterpret_cast<std::uintptr_t>(tensor->data);
        return address >= begin && address - begin <= source->size() &&
               ggml_nbytes(tensor) <= source->size() - (address - begin);
    };
    if (!source || !aliases(transient) || !aliases(retained)) return false;
    manager.release_compute_backend_params({transient, retained});
    std::filesystem::remove(path);
    manager.evict_compute_backend_params({transient});
    if (transient->data || !aliases(retained) || !manager.prepare_params({transient}) ||
        !aliases(transient) || !aliases(retained)) return false;
    std::vector<float> values(elements);
    for (const auto* tensor : {transient, retained}) {
        ggml_backend_tensor_get(tensor, values.data(), 0, values.size() * sizeof(float));
        for (int i = 0; i < elements; ++i) if (values[i] != float(i + 1)) return false;
    }
    manager.release_compute_backend_params({transient});
    return true;
}

// A configured split buffer remains the owner of a supported matrix even on
// shared Metal. Importing the source directly would bypass its placement.
bool checkResidentSplitPlacement(const std::filesystem::path& path, ggml_backend_t metal) {
    constexpr int side = 256;
    std::vector<float> values(side * side);
    for (int i = 0; i < side * side; ++i) values[i] = float(i + 1);
    {
        Context context(ggml_init({ggml_tensor_overhead(), nullptr, true}), ggml_free);
        auto* weight = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, side, side);
        ggml_set_name(weight, tensorName);
        weight->data = values.data();
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), gguf_free);
        gguf_add_tensor(file.get(), weight);
        if (!gguf_write_to_file(file.get(), path.string().c_str(), false)) return false;
    }
    Context context(ggml_init({ggml_tensor_overhead(), nullptr, true}), ggml_free);
    auto* weight = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, side, side);
    ggml_set_name(weight, tensorName);
    ModelManager manager;
    manager.set_n_threads(1);
    manager.set_enable_mmap(true);
    manager.set_writable_mmap(false);
    manager.loader().set_resident_memory(true);
    const auto split = ggml_backend_cpu_buffer_type();
    manager.set_split_buffer_type(metal, split, {});
    if (!manager.loader().init_from_file(path.string()) ||
        !manager.register_param_tensors("split fixture", {{tensorName, weight}},
            ModelManager::ResidencyMode::ParamBackend, metal, metal, nullptr, true) ||
        !manager.prepare_params({weight}) || !weight->buffer ||
        ggml_backend_buffer_get_type(weight->buffer) != split) return false;
    std::vector<float> actual(values.size());
    ggml_backend_tensor_get(weight, actual.data(), 0, actual.size() * sizeof(float));
    manager.release_compute_backend_params({weight});
    std::filesystem::remove(path);
    return actual == values;
}

}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    const auto directory = std::filesystem::path(argv[1]);
    std::filesystem::create_directories(directory);
    const auto path = directory / "mapped-weights.gguf";
    {
        Context context(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
        auto *weight = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, elements);
        ggml_set_name(weight, tensorName);
        std::vector<float> values(elements);
        for (int i = 0; i < elements; ++i) values[i] = i + 1;
        weight->data = values.data();
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), gguf_free);
        gguf_add_tensor(file.get(), weight);
        auto* second = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, elements);
        ggml_set_name(second, secondName); second->data = values.data();
        gguf_add_tensor(file.get(), second);
        if (!gguf_write_to_file(file.get(), path.string().c_str(), false)) return 2;
    }
    Backend cpu(ggml_backend_cpu_init(), ggml_backend_free);
    Backend metal(ggml_backend_metal_init(), ggml_backend_free);
    if (!cpu || !metal) return 3;
    if (!checkCpuSegmentStreaming(path, cpu.get())) return 10;
    if (!checkCpuSegmentStreaming(path, cpu.get(), false)) return 11;
    if (!checkCpuSegmentStreaming(path, metal.get(), true, true)) return 12;
    if (!check(path, cpu.get(), cpu.get())) return 4;
    if (!check(path, metal.get(), metal.get())) return 5;
    if (!check(path, metal.get(), cpu.get())) return 6;
    if (!check(path, metal.get(), metal.get(), ModelManager::ResidencyMode::Disk)) return 7;
    Buffer probe(ggml_backend_alloc_buffer(metal.get(), 256), ggml_backend_buffer_free);
    if (probe && ggml_backend_metal_buffer_is_shared(probe.get())
        && !checkCancelledStaging(path, metal.get(), cpu.get())) return 8;
    const auto residentParams = directory / "resident-param-weights.gguf";
    const auto mixed = directory / "mixed-resident-weights.gguf";
    std::filesystem::copy_file(path, residentParams, std::filesystem::copy_options::overwrite_existing);
    if (probe && ggml_backend_metal_buffer_is_shared(probe.get()))
        std::filesystem::copy_file(path, mixed, std::filesystem::copy_options::overwrite_existing);
    if (!check(path, metal.get(), metal.get(), ModelManager::ResidencyMode::Disk, true,
               probe && ggml_backend_metal_buffer_is_shared(probe.get()))) return 9;
    if (!check(residentParams, metal.get(), metal.get(), ModelManager::ResidencyMode::ParamBackend, true,
               probe && ggml_backend_metal_buffer_is_shared(probe.get()))) return 15;
    if (probe && ggml_backend_metal_buffer_is_shared(probe.get()) &&
        !checkMixedResidentLifetimes(mixed, metal.get())) return 16;
    if (!checkResidentSplitPlacement(directory / "split-resident-weights.gguf", metal.get())) return 17;
    // Safetensors commonly starts tensor payloads at a non-32-byte file
    // offset. The loader shifts the source allocation, not the tensor bytes.
    const auto unaligned = directory / "unaligned-weights.safetensors";
    {
        const auto bytes = std::size_t(elements) * sizeof(float);
        std::string header = std::string("{\"") + tensorName + "\":{\"dtype\":\"F32\",\"shape\":[" +
            std::to_string(elements) + "],\"data_offsets\":[0," + std::to_string(bytes) + "]}}";
        while ((8 + header.size()) % 32 != 20) header.push_back(' ');
        const auto length = std::uint64_t(header.size());
        char prefix[8]{}; for (unsigned i = 0; i < 8; ++i) prefix[i] = char((length >> (8 * i)) & 255);
        std::vector<float> values(elements);
        for (int i = 0; i < elements; ++i) values[i] = i + 1;
        std::ofstream out(unaligned, std::ios::binary);
        out.write(prefix, sizeof(prefix)); out.write(header.data(), std::streamsize(header.size()));
        out.write(reinterpret_cast<const char*>(values.data()), std::streamsize(bytes));
        if (!out) return 13;
    }
    if (!check(unaligned, metal.get(), metal.get(), ModelManager::ResidencyMode::Disk, true,
               probe && ggml_backend_metal_buffer_is_shared(probe.get()), 12)) return 14;
    std::filesystem::remove(path);
}
