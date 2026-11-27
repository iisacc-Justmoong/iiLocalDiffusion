#include "ImageFilterGeneration.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <stdexcept>

namespace iiLocalDiffusion {
namespace native_detail {
// The existing engine bridge owns scheduling and its established cache. The
// filter object supplies only owned data and explicit cancellation permission.
FilterExecutionResult executeNativeImageFilter(const ImageFilterGenerationRequest&,
                                                const MaskedImageConditioning&,
                                                const std::atomic_bool&);
}
namespace {
template<class T> FilterResult<T> failure(const char *message) { return std::unexpected(std::string(message)); }

bool count(int width,int height,std::size_t channels,std::size_t actual) {
    if (width<=0 || height<=0 || width>32768 || height>32768) return false;
    const auto w=std::size_t(width),h=std::size_t(height);
    return w<=std::numeric_limits<std::size_t>::max()/h && w*h<=std::numeric_limits<std::size_t>::max()/channels
        && w*h*channels==actual;
}
bool validSource(const FilterImage& source,const FilterSelection& selection) {
    return count(source.width,source.height,4,source.rgba.size()) &&
        selection.width==source.width && selection.height==source.height &&
        count(selection.width,selection.height,1,selection.coverage.size());
}
FilterRectangle selectionBounds(const FilterSelection& selection) {
    int left=selection.width,top=selection.height,right=-1,bottom=-1;
    for (int y=0;y<selection.height;++y) for (int x=0;x<selection.width;++x)
        if (selection.coverage[std::size_t(y)*selection.width+x]) {
            left=std::min(left,x); top=std::min(top,y); right=std::max(right,x); bottom=std::max(bottom,y);
        }
    return right<0 ? FilterRectangle{} : FilterRectangle{left,top,right-left+1,bottom-top+1};
}
bool inside(FilterRectangle r,int width,int height) {
    return r.x>=0 && r.y>=0 && r.width>0 && r.height>0 && r.x<=width && r.y<=height &&
        r.width<=width-r.x && r.height<=height-r.y;
}
bool validPrepared(const MaskedImageConditioning& p) {
    return validSource(p.source,p.selection) && inside(p.bounds,p.source.width,p.source.height) &&
        selectionBounds(p.selection)==p.bounds && inside(p.content,p.image.width,p.image.height) &&
        p.maxGenerationDimension>=64 && p.maxGenerationDimension<=4096 && p.maxGenerationDimension%64==0 &&
        p.image.width>=64 && p.image.height>=64 && p.image.width<=p.maxGenerationDimension &&
        p.image.height<=p.maxGenerationDimension && p.image.width%64==0 && p.image.height%64==0 &&
        count(p.image.width,p.image.height,3,p.image.rgb.size()) && count(p.image.width,p.image.height,1,p.mask.size()) &&
        std::any_of(p.mask.begin(),p.mask.end(),[](auto v) {return v!=0;});
}
int aligned(int size,int limit) { return (std::min(size,limit)+63)/64*64; }
std::uint8_t byte(double value) { return static_cast<std::uint8_t>(std::lround(std::clamp(value,0.,255.))); }

// Pixel-center bilinear sampling uses straight RGB and caller-selected matte.
// Padding extends edge colors but never extends the selection coverage.
std::array<double,3> sourceColor(const ImageFilterGenerationRequest& request,
                                 FilterRectangle bounds,double x,double y) {
    x=std::clamp(x,0.,double(bounds.width-1)); y=std::clamp(y,0.,double(bounds.height-1));
    const int x0=int(std::floor(x)),y0=int(std::floor(y));
    const int x1=std::min(x0+1,bounds.width-1),y1=std::min(y0+1,bounds.height-1);
    const double fx=x-x0,fy=y-y0;
    std::array<double,3> result{};
    for (int dy=0;dy<2;++dy) for (int dx=0;dx<2;++dx) {
        const int sx=dx?x1:x0,sy=dy?y1:y0;
        const double weight=(dx?fx:1-fx)*(dy?fy:1-fy);
        const auto offset=(std::size_t(bounds.y+sy)*request.source.width+bounds.x+sx)*4;
        const double alpha=request.source.rgba[offset+3]/255.;
        for (int c=0;c<3;++c)
            result[c]+=weight*(request.source.rgba[offset+c]*alpha+request.transparencyMatte[c]*(1-alpha));
    }
    return result;
}

// Sampling is restricted to content; letterbox pixels never reach the patch.
std::array<double,3> generatedColor(const NativeGenerationResult& image,FilterRectangle content,
                                    int x,int y,FilterRectangle bounds) {
    double sx=(x+.5)*content.width/bounds.width-.5,sy=(y+.5)*content.height/bounds.height-.5;
    sx=std::clamp(sx,0.,double(content.width-1)); sy=std::clamp(sy,0.,double(content.height-1));
    const int x0=int(std::floor(sx)),y0=int(std::floor(sy));
    const int x1=std::min(x0+1,content.width-1),y1=std::min(y0+1,content.height-1);
    const double fx=sx-x0,fy=sy-y0;
    std::array<double,3> result{};
    for (int dy=0;dy<2;++dy) for (int dx=0;dx<2;++dx) {
        const int px=dx?x1:x0,py=dy?y1:y0;
        const auto offset=(std::size_t(content.y+py)*image.width+content.x+px)*3;
        const double weight=(dx?fx:1-fx)*(dy?fy:1-fy);
        for (int c=0;c<3;++c) result[c]+=weight*image.rgb[offset+c];
    }
    return result;
}
} // namespace

FilterResult<FilterGenerationRoute> GenerationCapabilityResolver::execute(FilterBackendCapabilities caps) const {
    if (!caps.available) return failure<FilterGenerationRoute>("The generation backend is unavailable.");
    if (caps.inpaint) return FilterGenerationRoute::Inpaint;
    if (caps.imageToImage) return FilterGenerationRoute::ImageToImage;
    return failure<FilterGenerationRoute>("Masked and image-to-image generation are unavailable.");
}

FilterResult<MaskedImageConditioning> MaskedImageConditioningBuilder::execute(const ImageFilterGenerationRequest& request) const {
    if (!validSource(request.source,request.selection)) return failure<MaskedImageConditioning>("Invalid source image or selection.");
    if (request.maxGenerationDimension<64 || request.maxGenerationDimension>4096 || request.maxGenerationDimension%64)
        return failure<MaskedImageConditioning>("Maximum generation dimension must be a multiple of 64 in [64,4096].");
    const auto bounds=selectionBounds(request.selection);
    if (!bounds.width) return failure<MaskedImageConditioning>("The selection is empty.");
    try {
        MaskedImageConditioning result;
        result.source=request.source; result.selection=request.selection; result.bounds=bounds;
        result.maxGenerationDimension=request.maxGenerationDimension; result.transparencyMatte=request.transparencyMatte;
        const int w=aligned(bounds.width,request.maxGenerationDimension),h=aligned(bounds.height,request.maxGenerationDimension);
        const double scale=std::min(double(w)/bounds.width,double(h)/bounds.height);
        const int cw=std::clamp(int(std::lround(bounds.width*scale)),1,w),ch=std::clamp(int(std::lround(bounds.height*scale)),1,h);
        result.content={(w-cw)/2,(h-ch)/2,cw,ch};
        result.image={w,h,std::vector<std::uint8_t>(std::size_t(w)*h*3)};
        result.mask.assign(std::size_t(w)*h,0);
        for (int y=0;y<h;++y) for (int x=0;x<w;++x) {
            const int cx=std::clamp(x-result.content.x,0,cw-1),cy=std::clamp(y-result.content.y,0,ch-1);
            const double sx=(cx+.5)*bounds.width/cw-.5,sy=(cy+.5)*bounds.height/ch-.5;
            const auto color=sourceColor(request,bounds,sx,sy);
            const auto offset=(std::size_t(y)*w+x)*3;
            for (int c=0;c<3;++c) result.image.rgb[offset+c]=byte(color[c]);
            if (x>=result.content.x && x<result.content.x+cw && y>=result.content.y && y<result.content.y+ch) {
                const int px=std::clamp(int(std::floor((cx+.5)*bounds.width/cw)),0,bounds.width-1);
                const int py=std::clamp(int(std::floor((cy+.5)*bounds.height/ch)),0,bounds.height-1);
                result.mask[std::size_t(y)*w+x]=request.selection.coverage[std::size_t(bounds.y+py)*request.source.width+bounds.x+px];
            }
        }
        // Preserve small selected features when the bounding rectangle is downscaled.
        for (int y=0;y<bounds.height;++y) for (int x=0;x<bounds.width;++x) {
            const auto coverage=request.selection.coverage[std::size_t(bounds.y+y)*request.source.width+bounds.x+x];
            if (!coverage) continue;
            const int dx=result.content.x+std::min(cw-1,int((x+.5)*cw/bounds.width));
            const int dy=result.content.y+std::min(ch-1,int((y+.5)*ch/bounds.height));
            auto& value=result.mask[std::size_t(dy)*w+dx]; value=std::max(value,coverage);
        }
        return result;
    } catch (const std::bad_alloc&) { return failure<MaskedImageConditioning>("Unable to allocate conditioning buffers."); }
      catch (const std::length_error&) { return failure<MaskedImageConditioning>("Conditioning buffers exceed container limits."); }
}

FilterResult<FilterExecutionResult> GenerativeFilterExecution::execute(const ImageFilterGenerationRequest& request,
    const MaskedImageConditioning& conditioning,const std::atomic_bool& cancelled) const {
    if (!validPrepared(conditioning) || request.source!=conditioning.source || request.selection!=conditioning.selection ||
        request.maxGenerationDimension!=conditioning.maxGenerationDimension || request.transparencyMatte!=conditioning.transparencyMatte)
        return failure<FilterExecutionResult>("Conditioning does not match the current request.");
    if (!std::isfinite(request.imageStrength) || request.imageStrength<=0 || request.imageStrength>1)
        return failure<FilterExecutionResult>("Image strength must be finite and in (0,1].");
    if (request.components.hires)
        return failure<FilterExecutionResult>("Image-filter generation does not support Hires.");
    if (cancelled.load()) return failure<FilterExecutionResult>("Generation was cancelled.");
    try {
        auto result=native_detail::executeNativeImageFilter(request,conditioning,cancelled);
        if (result.image.cancelled) return failure<FilterExecutionResult>("Generation was cancelled.");
        if (!result.image.error.empty()) return std::unexpected(result.image.error);
        if (result.image.width!=conditioning.image.width || result.image.height!=conditioning.image.height ||
            !count(result.image.width,result.image.height,3,result.image.rgb.size()))
            return failure<FilterExecutionResult>("Native generation returned an invalid image.");
        return result;
    } catch (const std::bad_alloc&) { return failure<FilterExecutionResult>("Unable to allocate generation buffers."); }
      catch (const std::exception& error) { return std::unexpected(std::string(error.what())); }
}

FilterResult<GeneratedFilterPatch> GeneratedPatchNormalizer::execute(const MaskedImageConditioning& p,
    const FilterExecutionResult& generated) const {
    if (!validPrepared(p)) return failure<GeneratedFilterPatch>("Invalid or stale image conditioning.");
    const auto& image=generated.image;
    if (image.cancelled) return failure<GeneratedFilterPatch>("Generation was cancelled.");
    if (!image.error.empty()) return std::unexpected(image.error);
    if (image.width!=p.image.width || image.height!=p.image.height || !count(image.width,image.height,3,image.rgb.size()))
        return failure<GeneratedFilterPatch>("Generated image dimensions or RGB buffer are invalid.");
    try {
        GeneratedFilterPatch result;
        result.bounds=p.bounds; result.composite=p.source;
        result.patch={p.bounds.width,p.bounds.height,std::vector<std::uint8_t>(std::size_t(p.bounds.width)*p.bounds.height*4)};
        for (int y=0;y<p.bounds.height;++y) for (int x=0;x<p.bounds.width;++x) {
            const auto source=(std::size_t(p.bounds.y+y)*p.source.width+p.bounds.x+x);
            const auto alpha=p.selection.coverage[source];
            if (!alpha) continue;
            const auto generatedRgb=generatedColor(image,p.content,x,y,p.bounds);
            const auto patch=(std::size_t(y)*p.bounds.width+x)*4,original=source*4;
            const double sa=alpha/255.,da=p.source.rgba[original+3]/255.,outAlpha=sa+da*(1-sa);
            for (int c=0;c<3;++c) {
                result.patch.rgba[patch+c]=byte(generatedRgb[c]);
                result.composite.rgba[original+c]=byte((result.patch.rgba[patch+c]*sa+
                    p.source.rgba[original+c]*da*(1-sa))/outAlpha);
            }
            result.patch.rgba[patch+3]=alpha; result.composite.rgba[original+3]=byte(outAlpha*255);
        }
        return result;
    } catch (const std::bad_alloc&) { return failure<GeneratedFilterPatch>("Unable to allocate generated patch."); }
      catch (const std::length_error&) { return failure<GeneratedFilterPatch>("Generated patch exceeds container limits."); }
}
} // namespace iiLocalDiffusion
