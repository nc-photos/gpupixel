#include "gpupixel/filter/levels_filter.h"
#include <algorithm>
#include "core/gpupixel_context.h"

namespace {

const std::string kLevelsFragmentShaderString = R"(
    uniform sampler2D inputImageTexture;
    uniform lowp float inBlack;
    uniform lowp float inWhite;
    uniform lowp float outBlack;
    uniform lowp float outWhite;
    varying highp vec2 textureCoordinate;

    void main() {
      lowp vec4 color = texture2D(inputImageTexture, textureCoordinate);

      lowp vec3 normalized =
          clamp((color.rgb - vec3(inBlack)) / (vec3(inWhite) - vec3(inBlack)),
                vec3(0.0), vec3(1.0));
      color.rgb =
          vec3(outBlack) + normalized * (vec3(outWhite) - vec3(outBlack));

      gl_FragColor = color;
    })";

}

namespace gpupixel {

std::shared_ptr<LevelsFilter> LevelsFilter::Create() {
  auto ret = std::shared_ptr<LevelsFilter>(new LevelsFilter());
  gpupixel::GPUPixelContext::GetInstance()->SyncRunWithContext([&] {
    if (ret && !ret->Init()) {
      ret.reset();
    }
  });
  return ret;
}

bool LevelsFilter::Init() {
  if (!InitWithFragmentShaderString(kLevelsFragmentShaderString)) {
    return false;
  }

  inBlack_ = 0.01;
  RegisterProperty("inBlack", inBlack_,
                   "Input black point with range between 0 and 1.",
                   [this](float& level) {
                     setLevels(level, inWhite_, outBlack_, outWhite_);
                   });

  inWhite_ = 1;
  RegisterProperty("inWhite", inWhite_,
                   "Input white point with range between 0 and 1.",
                   [this](float& level) {
                     setLevels(inBlack_, level, outBlack_, outWhite_);
                   });

  outBlack_ = 0.01;
  RegisterProperty("outBlack", outBlack_,
                   "Output black point with range between 0 and 1.",
                   [this](float& level) {
                     setLevels(inBlack_, inWhite_, level, outWhite_);
                   });

  outWhite_ = 1;
  RegisterProperty("outWhite", outWhite_,
                   "Output white point with range between 0 and 1.",
                   [this](float& level) {
                     setLevels(inBlack_, inWhite_, outBlack_, level);
                   });

  return true;
}

void LevelsFilter::setLevels(const float inBlack,
                             const float inWhite,
                             const float outBlack,
                             const float outWhite) {
  inBlack_ = std::clamp(inBlack, 0.0f, 1.0f);
  inWhite_ = std::clamp(inWhite, 0.0f, 1.0f);
  outBlack_ = std::clamp(outBlack, 0.0f, 1.0f);
  outWhite_ = std::clamp(outWhite, 0.0f, 1.0f);
}

bool LevelsFilter::DoRender(bool updateSinks) {
  filter_program_->SetUniformValue("inBlack", inBlack_);
  filter_program_->SetUniformValue("inWhite", inWhite_);
  filter_program_->SetUniformValue("outBlack", outBlack_);
  filter_program_->SetUniformValue("outWhite", outWhite_);
  return Filter::DoRender(updateSinks);
}

}  // namespace gpupixel
