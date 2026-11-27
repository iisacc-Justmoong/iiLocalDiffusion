#include <iiLocalDiffusion>

// Verify the installed umbrella header, transitive C++23 requirement and
// library symbols with owned synthetic data. No model or external resource is
// loaded; the executable is an automated SDK consumer fixture.
int main() {
    iiLocalDiffusion::ImageFilterGenerationRequest request;
    request.source = {2, 1, {255, 0, 0, 255, 0, 255, 0, 255}};
    request.selection = {2, 1, {0, 255}};
    const auto result = iiLocalDiffusion::MaskedImageConditioningBuilder{}.execute(request);
    if (!result || result->bounds.x != 1 || result->bounds.y != 0 ||
        result->bounds.width != 1 || result->bounds.height != 1 ||
        result->image.width != 64 || result->image.height != 64) {
        return 1;
    }
    return 0;
}
