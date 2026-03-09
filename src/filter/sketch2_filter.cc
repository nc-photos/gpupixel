#include "gpupixel/filter/sketch2_filter.h"
#include <algorithm>
#include "core/gpupixel_context.h"

using namespace std;

namespace {

const std::string kSketch2FilterFragmentShaderString = R"(
    precision mediump float;

    uniform sampler2D inputImageTexture;
    uniform float edgeStrength;
    uniform float threshold;
    uniform float hatching;

    varying vec2 textureCoordinate;

    const vec3 bgColor = vec3(1.0);
    const vec3 fgColor = vec3(0.0);

    float getLuminance(vec3 color) {
      return dot(color, vec3(0.299, 0.587, 0.114));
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

    float doHatching(float brightness) {
      vec2 pos = textureCoordinate * 100.0;
      float pattern = 0.0;

      if (brightness < 0.3) {
        pattern += step(0.5, fract(pos.x + pos.y));
        pattern += step(0.5, fract(pos.x - pos.y));
      } else if (brightness < 0.6) {
        pattern += step(0.5, fract(pos.x + pos.y));
      }

      return pattern * 0.3;
    }

    void main() {
      float edge = doSobel(textureCoordinate) * edgeStrength;
      float sketch = 1.0 - smoothstep(threshold - 0.1, threshold + 0.1, edge);

      // Get original brightness for hatching
      vec3 color = texture2D(inputImageTexture, textureCoordinate).rgb;
      float brightness = getLuminance(color);

      float hatch = doHatching(brightness) * hatching;
      sketch = min(sketch - hatch, 1.0);

      vec3 finalColor = mix(fgColor, bgColor, sketch);
      gl_FragColor = vec4(finalColor, 1.0);
    })";

}

namespace gpupixel {

std::shared_ptr<Sketch2Filter> Sketch2Filter::Create() {
  auto ret = std::shared_ptr<Sketch2Filter>(new Sketch2Filter());
  gpupixel::GPUPixelContext::GetInstance()->SyncRunWithContext([&] {
    if (ret && !ret->Init()) {
      ret.reset();
    }
  });
  return ret;
}

bool Sketch2Filter::Init() {
  if (!InitWithFragmentShaderString(kSketch2FilterFragmentShaderString)) {
    return false;
  }

  edgeStrength_ = 1.0;
  RegisterProperty(
      "edgeStrength", edgeStrength_, "Edge strength",
      [this](float& edgeStrength) { setEdgeStrength(edgeStrength); });

  threshold_ = 0.2;
  RegisterProperty("threshold", threshold_, "Edge threshold",
                   [this](float& threshold) { setThreshold(threshold); });

  hatching_ = 0.3;
  RegisterProperty("hatching", hatching_,
                   "The intensity of the hatching effect",
                   [this](float& hatching) { setHatching(hatching); });

  return true;
}

void Sketch2Filter::setEdgeStrength(float edgeStrength) {
  edgeStrength_ = clamp(edgeStrength, .5f, 2.f);
}

void Sketch2Filter::setThreshold(float threshold) {
  threshold_ = clamp(threshold, 0.f, 1.f);
}

void Sketch2Filter::setHatching(float hatching) {
  hatching_ = clamp(hatching, 0.f, 1.f);
}

bool Sketch2Filter::DoRender(bool updateSinks) {
  filter_program_->SetUniformValue("edgeStrength", edgeStrength_);
  filter_program_->SetUniformValue("threshold", threshold_);
  filter_program_->SetUniformValue("hatching", hatching_);
  return Filter::DoRender(updateSinks);
}

}  // namespace gpupixel
