#include "gpupixel/filter/tint_filter.h"
#include "core/gpupixel_context.h"

namespace {

const std::string kTintFragmentShaderString = R"(
    precision highp float; uniform sampler2D inputImageTexture;
    uniform mediump float tintAdjustment;
    varying highp vec2 textureCoordinate;
    const highp vec4 kRGBToYPrime = vec4(0.2126, 0.7152, 0.0722, 0.0);
    const highp vec4 kRGBToU = vec4(-0.09991, -0.33609, 0.436, 0.0);
    const highp vec4 kRGBToV = vec4(0.615, -0.55861, -0.05639, 0.0);
    const highp vec4 kYUVToR = vec4(1.0, 0, 1.28033, 0.0);
    const highp vec4 kYUVToG = vec4(1.0, -0.21482, -0.38059, 0.0);
    const highp vec4 kYUVToB = vec4(1.0, 2.12798, 0.0, 0.0);

    void main() {
      // Sample the input pixel
      highp vec4 color = texture2D(inputImageTexture, textureCoordinate);

      // Convert to YUV
      highp float YPrime = dot(color, kRGBToYPrime);
      highp float U = dot(color, kRGBToU);
      highp float V = dot(color, kRGBToV);

      // Make the user's adjustments
      U = clamp(U + tintAdjustment, -0.436, 0.436);
      V = clamp(V + tintAdjustment, -0.615, 0.615);

      // Convert back to RGB
      highp vec4 yUV = vec4(YPrime, U, V, 0.0);
      color.r = dot(yUV, kYUVToR);
      color.g = dot(yUV, kYUVToG);
      color.b = dot(yUV, kYUVToB);

      // Save the result
      gl_FragColor = color;
    })";

}

namespace gpupixel {

std::shared_ptr<TintFilter> TintFilter::Create() {
  auto ret = std::shared_ptr<TintFilter>(new TintFilter());
  gpupixel::GPUPixelContext::GetInstance()->SyncRunWithContext([&] {
    if (ret && !ret->Init()) {
      ret.reset();
    }
  });
  return ret;
}

bool TintFilter::Init() {
  if (!InitWithFragmentShaderString(kTintFragmentShaderString)) {
    return false;
  }

  tintAdjustment_ = 0;
  RegisterProperty(
      "tintAdjustment", tintAdjustment_,
      "The tintAdjustment of the image with range between -1 and 1.",
      [this](float& tintAdjustment) { setTintAdjustment(tintAdjustment); });

  return true;
}

void TintFilter::setTintAdjustment(float tintAdjustment) {
  tintAdjustment_ = tintAdjustment;
  if (tintAdjustment_ > 1.0) {
    tintAdjustment_ = 1.0;
  } else if (tintAdjustment_ < -1.0) {
    tintAdjustment_ = -1.0;
  }
}

bool TintFilter::DoRender(bool updateSinks) {
  filter_program_->SetUniformValue("tintAdjustment", tintAdjustment_);
  return Filter::DoRender(updateSinks);
}

}  // namespace gpupixel
