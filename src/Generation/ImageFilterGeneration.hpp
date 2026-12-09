#pragma once

#include "NativeDiffusion.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <expected>
#include <string>
#include <vector>

namespace iiLocalDiffusion {

// Owned, packed row-major sRGB RGBA with straight alpha. The caller controls
// publication, storage and concurrent access; no file or GUI state is retained.
struct FilterImage final {
    int width = 0, height = 0;
    std::vector<std::uint8_t> rgba;
    bool operator==(const FilterImage&) const = default;
};
// Owned coverage: zero excludes a pixel and 255 fully selects it.
struct FilterSelection final {
    int width = 0, height = 0;
    std::vector<std::uint8_t> coverage;
    bool operator==(const FilterSelection&) const = default;
};
struct FilterRectangle final {
    int x = 0, y = 0, width = 0, height = 0;
    bool operator==(const FilterRectangle&) const = default;
};
template<class T> using FilterResult = std::expected<T, std::string>;

// A complete immutable-at-execution input snapshot. Native options retain the
// existing SDK contracts. Generation dimensions are derived from the selection;
// the request's native width/height are replaced. Transparent input is flattened
// against the explicitly configurable matte for RGB-only native models.
struct ImageFilterGenerationRequest final {
    FilterImage source;
    FilterSelection selection;
    NativeGenerationRequest generation;
    NativeGenerationOptions options;
    // This path is single-pass; requesting Hires is rejected rather than ignored.
    NativeModelComponents components = [] { NativeModelComponents value; value.hires=false; return value; }();
    NativeComputeBackend backend = NativeComputeBackend::Automatic;
    float imageStrength = .65f;
    int maxGenerationDimension = 4096; // [64,4096], multiple of 64.
    std::array<std::uint8_t,3> transparencyMatte{0,0,0};
};

enum class FilterGenerationRoute { ImageToImage, Inpaint };
// Capabilities are explicit data from the host/backend; this value does not
// inspect files, load models or claim that a model is usable by itself.
struct FilterBackendCapabilities final {
    bool available = false, imageToImage = false, inpaint = false;
};

// Selects a route only from supplied capability evidence. A loaded native
// model is checked again at execution to prevent stale capability claims.
struct GenerationCapabilityResolver final {
    [[nodiscard]] IILD_EXPORT FilterResult<FilterGenerationRoute>
    execute(FilterBackendCapabilities) const;
};

// Owns a source/selection snapshot and all model-sized RGB/mask pixels.
// bounds uses source coordinates; content excludes model-alignment padding.
struct MaskedImageConditioning final {
    FilterImage source;
    FilterSelection selection;
    FilterRectangle bounds, content;
    NativeReferenceImage image;
    std::vector<std::uint8_t> mask;
    int maxGenerationDimension = 4096;
    std::array<std::uint8_t,3> transparencyMatte{0,0,0};
};

// Extracts the tight positive-coverage bounds, letterboxes without distortion,
// and creates model-sized owned buffers. Invalid/empty/overflow inputs fail
// without changing the request. Concurrent calls require immutable inputs.
struct MaskedImageConditioningBuilder final {
    [[nodiscard]] IILD_EXPORT FilterResult<MaskedImageConditioning>
    execute(const ImageFilterGenerationRequest&) const;
};

// Carries the native result and the route established by its loaded context.
// Errors and cancellation are propagated instead of publishing partial pixels.
struct FilterExecutionResult final {
    NativeGenerationResult image;
    FilterGenerationRoute route = FilterGenerationRoute::ImageToImage;
};

// Executes exactly one prepared filter through the existing native engine.
// The selected model path, generation policy and cancellation flag are caller
// supplied. Existing native engine cache and synchronization remain in effect;
// no source/selection or external output is modified by this object.
struct GenerativeFilterExecution final {
    [[nodiscard]] IILD_EXPORT FilterResult<FilterExecutionResult> execute(
        const ImageFilterGenerationRequest&, const MaskedImageConditioning&,
        const std::atomic_bool& cancelled) const;
};

// Owns a tightly bounded RGBA patch and a complete composited source image.
struct GeneratedFilterPatch final {
    FilterRectangle bounds;
    FilterImage patch, composite;
};

// Resamples the actual generated content, applies the original coverage as
// patch alpha and composites source-over in encoded sRGB. Out-of-selection
// source bytes are preserved exactly. No model is run and inputs are borrowed
// only during the call; detached outputs may outlive them.
struct GeneratedPatchNormalizer final {
    [[nodiscard]] IILD_EXPORT FilterResult<GeneratedFilterPatch> execute(
        const MaskedImageConditioning&, const FilterExecutionResult&) const;
};

} // namespace iiLocalDiffusion
