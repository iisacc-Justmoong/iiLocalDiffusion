#include "Generation/ImageFilterGeneration.hpp"
#include <array>
#include <atomic>
#include <iostream>
#include <stdexcept>

using namespace iiLocalDiffusion;

namespace {
void require(bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
}

void conditioning() {
    ImageFilterGenerationRequest request;
    request.source = {4,3,std::vector<std::uint8_t>(4*3*4,255)};
    request.selection = {4,3,{0,255,255,0, 0,0,128,0, 0,0,0,0}};
    auto result=MaskedImageConditioningBuilder{}.execute(request);
    require(bool(result),"valid selection rejected");
    require(result->bounds.x==1 && result->bounds.y==0 && result->bounds.width==2 && result->bounds.height==2,
            "conditioning does not use tight selection bounds");
    require(result->image.width==64 && result->image.height==64 && result->mask.size()==64*64,
            "model input is not 64-pixel aligned");
    request.selection.coverage.assign(12,0);
    require(!MaskedImageConditioningBuilder{}.execute(request),"empty selection accepted");
    request.selection.coverage.pop_back();
    require(!MaskedImageConditioningBuilder{}.execute(request),"malformed selection accepted");
    request.selection={4,3,{0,0,0,0, 255,255,255,0, 0,0,0,0}};
    auto wide=MaskedImageConditioningBuilder{}.execute(request);
    require(wide && wide->content.width==64 && wide->content.height<64 && wide->content.y>0,
            "conditioning stretches selection instead of padding its aspect ratio");
    require(wide->mask.front()==0,"model padding has selection coverage");
}

void capability() {
    GenerationCapabilityResolver resolver;
    auto inpaint=resolver.execute({true,true,true});
    auto inpaintOnly=resolver.execute({true,false,true});
    auto fallback=resolver.execute({true,true,false});
    require(inpaint && *inpaint==FilterGenerationRoute::Inpaint,"native inpaint route not selected");
    require(inpaintOnly && *inpaintOnly==FilterGenerationRoute::Inpaint,"inpaint-only backend was rejected");
    require(fallback && *fallback==FilterGenerationRoute::ImageToImage,"image-to-image fallback not selected");
    require(!resolver.execute({false,true,true}) && !resolver.execute({true,false,false}),
            "unavailable capability accepted");
}

void normalize() {
    ImageFilterGenerationRequest request;
    request.source={3,2,{255,0,0,255, 255,0,0,255, 255,0,0,255,
                         255,0,0,255, 255,0,0,255, 255,0,0,255}};
    request.selection={3,2,{0,255,0, 0,128,0}};
    auto prepared=MaskedImageConditioningBuilder{}.execute(request);
    require(bool(prepared),"preparation failed");
    FilterExecutionResult generated;
    generated.image.width=prepared->image.width; generated.image.height=prepared->image.height;
    for (int i=0;i<generated.image.width*generated.image.height;++i)
        generated.image.rgb.insert(generated.image.rgb.end(),{0,0,255});
    auto out=GeneratedPatchNormalizer{}.execute(*prepared,generated);
    require(out && out->bounds.x==1 && out->bounds.y==0 && out->patch.width==1 && out->patch.height==2,
            "patch position or dimensions differ from selection bounds");
    require(out->patch.rgba[3]==255 && out->patch.rgba[7]==128,"patch lost original mask alpha");
    require(out->composite.rgba[0]==255 && out->composite.rgba[2]==0,
            "unselected source pixel changed");
    const auto p=(3+1)*4;
    require(out->composite.rgba[p]>=126 && out->composite.rgba[p]<=127 &&
            out->composite.rgba[p+2]>=128 && out->composite.rgba[p+2]<=129,
            "partial selection was not source-over composited");
    generated.image.rgb.pop_back();
    require(!GeneratedPatchNormalizer{}.execute(*prepared,generated),"malformed backend output accepted");
    ImageFilterGenerationRequest rounding;
    rounding.source={2,1,{0,0,0,255,0,0,0,255}};
    rounding.selection={2,1,{128,128}};
    auto small=MaskedImageConditioningBuilder{}.execute(rounding);
    require(bool(small),"rounding fixture preparation failed");
    FilterExecutionResult gradient;
    gradient.image.width=small->image.width; gradient.image.height=small->image.height;
    gradient.image.rgb.resize(std::size_t(gradient.image.width)*gradient.image.height*3);
    for (int y=0;y<gradient.image.height;++y) for (int x=0;x<gradient.image.width;++x)
        gradient.image.rgb[(std::size_t(y)*gradient.image.width+x)*3]=std::uint8_t(x%2==0);
    auto rounded=GeneratedPatchNormalizer{}.execute(*small,gradient);
    require(rounded && rounded->patch.rgba[0]==1 && rounded->composite.rgba[0]==1,
            "returned patch and composite disagree after RGB quantization");
}

void execution() {
    ImageFilterGenerationRequest request;
    request.source={1,1,{10,20,30,255}}; request.selection={1,1,{255}};
    auto prepared=MaskedImageConditioningBuilder{}.execute(request);
    require(bool(prepared),"execution fixture preparation failed");
    std::atomic_bool cancelled{false};
    auto result=GenerativeFilterExecution{}.execute(request,*prepared,cancelled);
    require(result && result->route==FilterGenerationRoute::Inpaint && result->image.rgb.front()==42,
            "execution did not return the backend image and route");
    request.components.hires=true;
    require(!GenerativeFilterExecution{}.execute(request,*prepared,cancelled),"unsupported Hires was silently ignored");
    request.components.hires=false;
    request.generation.seed=2;
    require(!GenerativeFilterExecution{}.execute(request,*prepared,cancelled),"backend error was ignored");
    request.generation.seed=3;
    require(!GenerativeFilterExecution{}.execute(request,*prepared,cancelled),"backend cancellation was ignored");
    request.generation.seed=0; request.source.rgba[0]=50;
    require(!GenerativeFilterExecution{}.execute(request,*prepared,cancelled),"stale conditioning was accepted");
    request.source.rgba[0]=10; cancelled=true;
    require(!GenerativeFilterExecution{}.execute(request,*prepared,cancelled),"cancelled work was accepted");
}
} // namespace

int main() {
    try { conditioning(); capability(); normalize(); execution(); }
    catch (const std::exception &error) { std::cerr<<error.what()<<'\n'; return 1; }
}
