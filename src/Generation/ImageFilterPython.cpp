#include "ImageFilterGeneration.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

namespace py = pybind11;
using namespace iiLocalDiffusion;

namespace {
// Python owns copied byte strings; no borrowed Python buffer survives a call.
std::vector<std::uint8_t> unpack(py::bytes bytes) {
    const std::string value=bytes;
    return {value.begin(),value.end()};
}
py::bytes pack(const std::vector<std::uint8_t>& bytes) {
    return py::bytes(reinterpret_cast<const char*>(bytes.data()),bytes.size());
}
template<class T> T checked(FilterResult<T> result) {
    if (!result) throw py::value_error(result.error());
    return std::move(*result);
}
// The flag grants only atomic cancellation access. Its owner supplies its
// lifetime, and Python may update it while native work runs without the GIL.
struct CancellationFlag final { std::atomic_bool cancelled{false}; };
}

PYBIND11_MODULE(iild_image_filter, module) {
    module.doc()="In-memory masked image generation with iiLocalDiffusion";
    py::class_<FilterImage>(module,"FilterImage").def(py::init<>())
        .def(py::init([](int width,int height,py::bytes pixels) { return FilterImage{width,height,unpack(pixels)}; }))
        .def_readwrite("width",&FilterImage::width).def_readwrite("height",&FilterImage::height)
        .def_property("rgba",[](const FilterImage& image) {return pack(image.rgba);},
                      [](FilterImage& image,py::bytes value) {image.rgba=unpack(value);});
    py::class_<FilterSelection>(module,"FilterSelection").def(py::init<>())
        .def(py::init([](int width,int height,py::bytes pixels) {return FilterSelection{width,height,unpack(pixels)};}))
        .def_readwrite("width",&FilterSelection::width).def_readwrite("height",&FilterSelection::height)
        .def_property("coverage",[](const FilterSelection& mask) {return pack(mask.coverage);},
                      [](FilterSelection& mask,py::bytes value) {mask.coverage=unpack(value);});
    py::class_<FilterRectangle>(module,"FilterRectangle").def(py::init<>())
        .def_readwrite("x",&FilterRectangle::x).def_readwrite("y",&FilterRectangle::y)
        .def_readwrite("width",&FilterRectangle::width).def_readwrite("height",&FilterRectangle::height);
    py::class_<NativeGenerationRequest>(module,"NativeGenerationRequest").def(py::init<>())
        .def_readwrite("model_path",&NativeGenerationRequest::modelPath).def_readwrite("prompt",&NativeGenerationRequest::prompt)
        .def_readwrite("width",&NativeGenerationRequest::width).def_readwrite("height",&NativeGenerationRequest::height)
        .def_readwrite("steps",&NativeGenerationRequest::steps).def_readwrite("seed",&NativeGenerationRequest::seed)
        .def_readwrite("timeout_milliseconds",&NativeGenerationRequest::timeoutMilliseconds)
        .def_readwrite("q8_cache_directory",&NativeGenerationRequest::q8CacheDirectory);
    py::class_<NativeLoRA>(module,"NativeLoRA").def(py::init<>())
        .def_readwrite("path",&NativeLoRA::path).def_readwrite("strength",&NativeLoRA::strength);
    py::class_<NativeGenerationOptions>(module,"NativeGenerationOptions").def(py::init<>())
        .def_readwrite("negative_prompt",&NativeGenerationOptions::negativePrompt)
        .def_readwrite("loras",&NativeGenerationOptions::loras)
        .def_readwrite("resource_directory",&NativeGenerationOptions::resourceDirectory)
        .def_readwrite("default_modifiers",&NativeGenerationOptions::defaultModifiers);
    py::enum_<NativeComputeBackend>(module,"NativeComputeBackend")
        .value("AUTOMATIC",NativeComputeBackend::Automatic).value("CPU",NativeComputeBackend::Cpu);
    py::enum_<NativePrediction>(module,"NativePrediction")
        .value("AUTOMATIC",NativePrediction::Automatic).value("EPSILON",NativePrediction::Epsilon)
        .value("V_PREDICTION",NativePrediction::VPrediction);
    py::class_<NativeModelComponents>(module,"NativeModelComponents").def(py::init<>())
        .def_readwrite("clip_l",&NativeModelComponents::clipL).def_readwrite("clip_g",&NativeModelComponents::clipG)
        .def_readwrite("t5xxl",&NativeModelComponents::t5xxl).def_readwrite("llm",&NativeModelComponents::llm)
        .def_readwrite("vae",&NativeModelComponents::vae).def_readwrite("guidance_scale",&NativeModelComponents::guidanceScale)
        .def_readwrite("distilled_guidance",&NativeModelComponents::distilledGuidance)
        .def_readwrite("hires",&NativeModelComponents::hires).def_readwrite("prediction",&NativeModelComponents::prediction);
    py::class_<ImageFilterGenerationRequest>(module,"ImageFilterGenerationRequest").def(py::init<>())
        .def_readwrite("source",&ImageFilterGenerationRequest::source)
        .def_readwrite("selection",&ImageFilterGenerationRequest::selection)
        .def_readwrite("generation",&ImageFilterGenerationRequest::generation)
        .def_readwrite("options",&ImageFilterGenerationRequest::options)
        .def_readwrite("components",&ImageFilterGenerationRequest::components)
        .def_readwrite("backend",&ImageFilterGenerationRequest::backend)
        .def_readwrite("image_strength",&ImageFilterGenerationRequest::imageStrength)
        .def_readwrite("max_generation_dimension",&ImageFilterGenerationRequest::maxGenerationDimension)
        .def_readwrite("transparency_matte",&ImageFilterGenerationRequest::transparencyMatte);
    py::enum_<FilterGenerationRoute>(module,"FilterGenerationRoute")
        .value("IMAGE_TO_IMAGE",FilterGenerationRoute::ImageToImage).value("INPAINT",FilterGenerationRoute::Inpaint);
    py::class_<FilterBackendCapabilities>(module,"FilterBackendCapabilities").def(py::init<>())
        .def_readwrite("available",&FilterBackendCapabilities::available)
        .def_readwrite("image_to_image",&FilterBackendCapabilities::imageToImage)
        .def_readwrite("inpaint",&FilterBackendCapabilities::inpaint);
    py::class_<GenerationCapabilityResolver>(module,"GenerationCapabilityResolver").def(py::init<>())
        .def("execute",[](const GenerationCapabilityResolver& self,FilterBackendCapabilities capabilities) {
            return checked(self.execute(capabilities));
        });
    py::class_<NativeReferenceImage>(module,"NativeReferenceImage").def(py::init<>())
        .def_readwrite("width",&NativeReferenceImage::width).def_readwrite("height",&NativeReferenceImage::height)
        .def_property("rgb",[](const NativeReferenceImage& image){return pack(image.rgb);},
                      [](NativeReferenceImage& image,py::bytes value){image.rgb=unpack(value);});
    py::class_<MaskedImageConditioning>(module,"MaskedImageConditioning").def(py::init<>())
        .def_readwrite("source",&MaskedImageConditioning::source).def_readwrite("selection",&MaskedImageConditioning::selection)
        .def_readwrite("bounds",&MaskedImageConditioning::bounds).def_readwrite("content",&MaskedImageConditioning::content)
        .def_readwrite("image",&MaskedImageConditioning::image)
        .def_property("mask",[](const MaskedImageConditioning& value){return pack(value.mask);},
                      [](MaskedImageConditioning& value,py::bytes mask){value.mask=unpack(mask);})
        .def_readwrite("max_generation_dimension",&MaskedImageConditioning::maxGenerationDimension)
        .def_readwrite("transparency_matte",&MaskedImageConditioning::transparencyMatte);
    py::class_<MaskedImageConditioningBuilder>(module,"MaskedImageConditioningBuilder").def(py::init<>())
        .def("execute",[](const MaskedImageConditioningBuilder& self,const ImageFilterGenerationRequest& request) {
            return checked(self.execute(request));
        });
    py::class_<NativeGenerationResult>(module,"NativeGenerationResult").def(py::init<>())
        .def_readwrite("width",&NativeGenerationResult::width).def_readwrite("height",&NativeGenerationResult::height)
        .def_readwrite("cancelled",&NativeGenerationResult::cancelled).def_readwrite("error",&NativeGenerationResult::error)
        .def_readonly("model_cache_hit",&NativeGenerationResult::modelCacheHit)
        .def_property("rgb",[](const NativeGenerationResult& image){return pack(image.rgb);},
                      [](NativeGenerationResult& image,py::bytes value){image.rgb=unpack(value);});
    py::class_<FilterExecutionResult>(module,"FilterExecutionResult").def(py::init<>())
        .def_readwrite("image",&FilterExecutionResult::image).def_readwrite("route",&FilterExecutionResult::route);
    py::class_<CancellationFlag>(module,"CancellationFlag").def(py::init<>())
        .def_property("cancelled",[](const CancellationFlag& flag){return flag.cancelled.load();},
                      [](CancellationFlag& flag,bool value){flag.cancelled.store(value);});
    py::class_<GenerativeFilterExecution>(module,"GenerativeFilterExecution").def(py::init<>())
        .def("execute",[](const GenerativeFilterExecution& self,const ImageFilterGenerationRequest& input,
                          const MaskedImageConditioning& conditioning,CancellationFlag& flag) {
            // Value snapshots prevent other Python threads from mutating borrowed
            // request data while the GIL is released during native computation.
            auto request=input; auto prepared=conditioning;
            auto result=[&] { py::gil_scoped_release release; return self.execute(request,prepared,flag.cancelled); }();
            return checked(std::move(result));
        });
    py::class_<GeneratedFilterPatch>(module,"GeneratedFilterPatch")
        .def_readonly("bounds",&GeneratedFilterPatch::bounds).def_readonly("patch",&GeneratedFilterPatch::patch)
        .def_readonly("composite",&GeneratedFilterPatch::composite);
    py::class_<GeneratedPatchNormalizer>(module,"GeneratedPatchNormalizer").def(py::init<>())
        .def("execute",[](const GeneratedPatchNormalizer& self,const MaskedImageConditioning& conditioning,
                          const FilterExecutionResult& generated) {return checked(self.execute(conditioning,generated));});
}
