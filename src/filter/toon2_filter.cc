#include "gpupixel/filter/toon2_filter.h"
#include "core/gpupixel_context.h"

namespace {

const std::string kToon2FragmentShaderString = R"(
    precision highp float;
    uniform sampler2D inputImageTexture;
    uniform float edgeThreshold;
    uniform float quantizationLevels;

    varying vec2 textureCoordinate;

    const vec3 edgeColor = vec3(0.0, 0.0, 0.0);

    float getLuminance(vec3 color) {
      return dot(color, vec3(0.299, 0.587, 0.114));
    }

    vec3 posterize(vec3 color, float levels) {
      return floor(color * levels + 0.5) / levels;
    }

    float doSobel(vec2 uv) {
      vec2 texelSize = vec2(0.001);

      float tl = getLuminance(texture2D(inputImageTexture, uv + vec2(-texelSize.x,  texelSize.y)).rgb);
      float tc = getLuminance(texture2D(inputImageTexture, uv + vec2(0.0,           texelSize.y)).rgb);
      float tr = getLuminance(texture2D(inputImageTexture, uv + vec2( texelSize.x,  texelSize.y)).rgb);

      float ml = getLuminance(texture2D(inputImageTexture, uv + vec2(-texelSize.x, 0.0)).rgb);
      float mr = getLuminance(texture2D(inputImageTexture, uv + vec2( texelSize.x, 0.0)).rgb);

      float bl = getLuminance(texture2D(inputImageTexture, uv + vec2(-texelSize.x, -texelSize.y)).rgb);
      float bc = getLuminance(texture2D(inputImageTexture, uv + vec2(0.0,          -texelSize.y)).rgb);
      float br = getLuminance(texture2D(inputImageTexture, uv + vec2( texelSize.x, -texelSize.y)).rgb);

      float gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
      float gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;

      return sqrt(gx * gx + gy * gy);
    }

    void main() {
      vec4 color = texture2D(inputImageTexture, textureCoordinate);
      vec3 posterizedImageColor = posterize(color.rgb, quantizationLevels);

      float edge = doSobel(textureCoordinate) * 1.1;
      float isEdge = smoothstep(edgeThreshold - 0.1, edgeThreshold + 0.1, edge);

      vec3 finalColor = mix(posterizedImageColor, edgeColor, isEdge);
      gl_FragColor = vec4(finalColor, color.a);
    })";

}

namespace gpupixel {

std::shared_ptr<Toon2Filter> Toon2Filter::Create() {
  auto ret = std::shared_ptr<Toon2Filter>(new Toon2Filter());
  gpupixel::GPUPixelContext::GetInstance()->SyncRunWithContext([&] {
    if (ret && !ret->Init()) {
      ret.reset();
    }
  });
  return ret;
}

bool Toon2Filter::Init() {
  if (!InitWithFragmentShaderString(kToon2FragmentShaderString)) {
    return false;
  }

  threshold_ = 0.2;
  RegisterProperty("edgeThreshold", threshold_,
                   "The threshold at which to apply the edges",
                   [this](float& threshold) { setThreshold(threshold); });

  quantizationLevels_ = 10.0;
  RegisterProperty("quantizationLevels", quantizationLevels_,
                   "The levels of quantization for the posterization of colors "
                   "within the scene",
                   [this](float& quantizationLevels) {
                     setQuantizationLevels(quantizationLevels);
                   });

  return true;
}

void Toon2Filter::setThreshold(float threshold) {
  threshold_ = threshold;
}

void Toon2Filter::setQuantizationLevels(float quantizationLevels) {
  quantizationLevels_ = quantizationLevels;
}

bool Toon2Filter::DoRender(bool updateSinks) {
  filter_program_->SetUniformValue("edgeThreshold", threshold_);
  filter_program_->SetUniformValue("quantizationLevels", quantizationLevels_);
  return Filter::DoRender(updateSinks);
}

}  // namespace gpupixel
