#include "Generation/ImageFilterGeneration.hpp"

// Model-free native boundary fixture. It returns owned RGB or explicit errors
// according to the request seed; it never loads weights or accesses resources.
namespace iiLocalDiffusion::native_detail {
FilterExecutionResult executeNativeImageFilter(const ImageFilterGenerationRequest& request,
                                               const MaskedImageConditioning& input,
                                               const std::atomic_bool&) {
    FilterExecutionResult result;
    if (request.generation.seed==2) { result.image.error="fixture failure"; return result; }
    if (request.generation.seed==3) { result.image.cancelled=true; return result; }
    result.route=FilterGenerationRoute::Inpaint;
    result.image.width=input.image.width; result.image.height=input.image.height;
    result.image.rgb.assign(std::size_t(input.image.width)*input.image.height*3,42);
    return result;
}
}
