#include "gpupixel/filter/mlkit_face_reshape_filter.h"
#include "core/gpupixel_context.h"

using namespace std;

namespace {

const std::string kFragmentShaderString = R"(
    precision highp float;
    uniform sampler2D inputImageTexture;

    uniform highp float aspectRatio;
    uniform float thinFaceDelta;
    uniform float bigEyeDelta;

    uniform int hasFace;
    uniform float facePoints[36 * 2];
    uniform float noseBridgePoints[4 * 2];
    uniform float noseBottomPoints[7 * 2];
    uniform float leftEyePoints[17 * 2];
    uniform float rightEyePoints[17 * 2];

    varying vec2 textureCoordinate;

    vec2 enlargeEye(vec2 textureCoord, vec2 originPosition, float radius, float delta) {
      float weight = distance(vec2(textureCoord.x, textureCoord.y / aspectRatio), vec2(originPosition.x, originPosition.y / aspectRatio)) / radius;

      weight = 1.0 - (1.0 - weight * weight) * delta;
      weight = clamp(weight,0.0,1.0);
      textureCoord = originPosition + (textureCoord - originPosition) * weight;
      return textureCoord;
    }

    vec2 curveWarp(vec2 textureCoord, vec2 originPosition, vec2 targetPosition, float delta) {
      vec2 offset = vec2(0.0);
      vec2 result = vec2(0.0);
      vec2 direction = (targetPosition - originPosition) * delta;

      float radius = distance(vec2(targetPosition.x, targetPosition.y / aspectRatio), vec2(originPosition.x, originPosition.y / aspectRatio));
      float ratio = distance(vec2(textureCoord.x, textureCoord.y / aspectRatio), vec2(originPosition.x, originPosition.y / aspectRatio)) / radius;

      ratio = 1.0 - ratio;
      ratio = clamp(ratio, 0.0, 1.0);
      offset = direction * ratio;

      result = textureCoord - offset;

      return result;
    }

    vec2 thinFace(vec2 currentCoordinate) {
      currentCoordinate = curveWarp(
        currentCoordinate,
        vec2(facePoints[28 * 2], facePoints[28 * 2 + 1]),
        vec2(noseBridgePoints[1 * 2], noseBridgePoints[1 * 2 + 1]),
        thinFaceDelta
      );
      currentCoordinate = curveWarp(
        currentCoordinate,
        vec2(facePoints[8 * 2], facePoints[8 * 2 + 1]),
        vec2(noseBridgePoints[1 * 2], noseBridgePoints[1 * 2 + 1]),
        thinFaceDelta
      );
      currentCoordinate = curveWarp(
        currentCoordinate,
        vec2(facePoints[26 * 2], facePoints[26 * 2 + 1]),
        vec2(noseBridgePoints[2 * 2], noseBridgePoints[2 * 2 + 1]),
        thinFaceDelta
      );
      currentCoordinate = curveWarp(
        currentCoordinate,
        vec2(facePoints[10 * 2], facePoints[10 * 2 + 1]),
        vec2(noseBridgePoints[2 * 2], noseBridgePoints[2 * 2 + 1]),
        thinFaceDelta
      );
      currentCoordinate = curveWarp(
        currentCoordinate,
        vec2(facePoints[23 * 2], facePoints[23 * 2 + 1]),
        vec2(noseBridgePoints[3 * 2], noseBridgePoints[3 * 2 + 1]),
        thinFaceDelta
      );
      currentCoordinate = curveWarp(
        currentCoordinate,
        vec2(facePoints[13 * 2], facePoints[13 * 2 + 1]),
        vec2(noseBridgePoints[3 * 2], noseBridgePoints[3 * 2 + 1]),
        thinFaceDelta
      );
      currentCoordinate = curveWarp(
        currentCoordinate,
        vec2(facePoints[20 * 2], facePoints[20 * 2 + 1]),
        vec2(noseBottomPoints[3 * 2], noseBottomPoints[3 * 2 + 1]),
        thinFaceDelta
      );
      currentCoordinate = curveWarp(
        currentCoordinate,
        vec2(facePoints[16 * 2], facePoints[16 * 2 + 1]),
        vec2(noseBottomPoints[3 * 2], noseBottomPoints[3 * 2 + 1]),
        thinFaceDelta
      );
      currentCoordinate = curveWarp(
        currentCoordinate,
        vec2(facePoints[18 * 2], facePoints[18 * 2 + 1]),
        vec2(noseBottomPoints[3 * 2], noseBottomPoints[3 * 2 + 1]),
        thinFaceDelta
      );

      return currentCoordinate;
    }

    vec2 bigEye(vec2 currentCoordinate) {
      vec2 originPointL = vec2(leftEyePoints[16 * 2], leftEyePoints[16 * 2 + 1]);
      vec2 targetPointL = vec2(leftEyePoints[4 * 2], leftEyePoints[4 * 2 + 1]);
      float radiusL = distance(vec2(targetPointL.x, targetPointL.y / aspectRatio), vec2(originPointL.x, originPointL.y / aspectRatio));
      radiusL = radiusL * 5.;
      currentCoordinate = enlargeEye(currentCoordinate, originPointL, radiusL, bigEyeDelta);

      vec2 originPointR = vec2(rightEyePoints[16 * 2], rightEyePoints[16 * 2 + 1]);
      vec2 targetPointR = vec2(rightEyePoints[4 * 2], rightEyePoints[4 * 2 + 1]);
      float radiusR = distance(vec2(targetPointR.x, targetPointR.y / aspectRatio), vec2(originPointR.x, originPointR.y / aspectRatio));
      radiusR = radiusR * 5.;
      currentCoordinate = enlargeEye(currentCoordinate, originPointR, radiusR, bigEyeDelta);

      return currentCoordinate;
    }

    void main()
    {
      vec2 positionToUse = textureCoordinate;

      if (hasFace == 1) {
        positionToUse = thinFace(positionToUse);
        positionToUse = bigEye(positionToUse);
      }

      gl_FragColor = texture2D(inputImageTexture, positionToUse);
    })";

}  // namespace

namespace gpupixel {

std::shared_ptr<MlkitFaceReshapeFilter> MlkitFaceReshapeFilter::Create() {
  auto ret =
      std::shared_ptr<MlkitFaceReshapeFilter>(new MlkitFaceReshapeFilter());
  gpupixel::GPUPixelContext::GetInstance()->SyncRunWithContext([&] {
    if (ret && !ret->Init()) {
      ret.reset();
    }
  });
  return ret;
}

bool MlkitFaceReshapeFilter::Init() {
  if (!InitWithFragmentShaderString(kFragmentShaderString)) {
    return false;
  }
  RegisterProperty("thinFace", 0, "Adjust jawline, between -1 and 1.",
                   [this](float& val) { SetFaceSlimLevel(val); });

  RegisterProperty("bigEye", 0, "Adjust the size of eyes, between 0 and 1.",
                   [this](float& val) { SetEyeZoomLevel(val); });

  this->thinFaceDelta_ = 0.0;
  this->bigEyeDelta_ = 0.0;
  return true;
}

bool MlkitFaceReshapeFilter::DoRender(bool updateSinks) {
  float aspect = (float)framebuffer_->GetWidth() / framebuffer_->GetHeight();
  filter_program_->SetUniformValue("aspectRatio", aspect);
  filter_program_->SetUniformValue("thinFaceDelta", thinFaceDelta_);
  filter_program_->SetUniformValue("bigEyeDelta", bigEyeDelta_);
  filter_program_->SetUniformValue("hasFace", hasFace_);
  if (hasFace_) {
    filter_program_->SetUniformValue("facePoints", facePoints_.data(),
                                     static_cast<int>(facePoints_.size()));
    filter_program_->SetUniformValue("leftEyePoints", leftEyePoints_.data(),
                                     static_cast<int>(leftEyePoints_.size()));
    filter_program_->SetUniformValue("rightEyePoints", rightEyePoints_.data(),
                                     static_cast<int>(rightEyePoints_.size()));
    filter_program_->SetUniformValue(
        "noseBridgePoints", noseBridgePoints_.data(),
        static_cast<int>(noseBridgePoints_.size()));
    filter_program_->SetUniformValue(
        "noseBottomPoints", noseBottomPoints_.data(),
        static_cast<int>(noseBottomPoints_.size()));
  }
  return Filter::DoRender(updateSinks);
}

void MlkitFaceReshapeFilter::SetFaceLandmarks(const vector<float>& face,
                                              const vector<float>& leftEye,
                                              const vector<float>& rightEye,
                                              const vector<float>& noseBridge,
                                              const vector<float>& noseBottom) {
  if (face.size() == 0 || leftEye.size() == 0 || rightEye.size() == 0 ||
      noseBridge.size() == 0 || noseBottom.size() == 0) {
    hasFace_ = false;
    return;
  }

  facePoints_ = face;
  leftEyePoints_ = leftEye;
  rightEyePoints_ = rightEye;
  noseBridgePoints_ = noseBridge;
  noseBottomPoints_ = noseBottom;
  hasFace_ = true;
}

#pragma mark - face slim
void MlkitFaceReshapeFilter::SetFaceSlimLevel(float level) {
  thinFaceDelta_ = level;
}

#pragma mark - eye zoom
void MlkitFaceReshapeFilter::SetEyeZoomLevel(float level) {
  bigEyeDelta_ = level;
}

}  // namespace gpupixel
