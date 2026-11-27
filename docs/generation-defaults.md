# 이미지 생성 리소스와 기본값

기본 설치와 소스 트리의 기본 생성 카탈로그는 학습된 모델 파라미터를
포함하지 않는다. `resources/empty/generation-defaults.json`은 빈 LoRA 및
네거티브 임베딩 목록만 선언한다. 설치본에서는 같은 명세가
`share/iiLocalDiffusion/resources/generation-defaults.json`에 위치한다.
체크포인트, VAE, 텍스트 인코더, 임베딩, LoRA와 기타 학습 가중치는
호출자가 선택한 모델에 포함되어 있거나 별도로 명시해야 한다.

기본 카탈로그는 네거티브 토큰과 LoRA를 자동 추가하지 않는다. 명시적
`--text-embedding`, `--lora`, `--vae` 및 해당 네이티브 구성 요소 API는
계속 사용할 수 있다. 숫자 샘플링 기본값은 학습 가중치와 별개이다.
설치 정책은 [빈 학습 가중치 설치 계약](empty-pretrained-parameters.md)을 따른다.

## 호출자가 선택한 카탈로그

`IILD_GENERATION_RESOURCES`, `--generation-resources` 또는
`NativeGenerationOptions::resourceDirectory`로 호출자가 관리하는 별도의
카탈로그를 선택할 수 있다. 이때에만 해당 명세에 등록된 LoRA, 네거티브
임베딩 또는 필수 구성 요소의 폴백이 사용될 수 있다. 명시한 LoRA는
카탈로그의 LoRA보다 우선한다. `--no-default-modifiers`와
`defaultModifiers=false`는 선택 카탈로그의 선택적 수정자를 끈다.
필수 VAE 및 인코더의 폴백은 별도 계약이다.

`fallback_loras`는 파일·강도·모델 계열·크기·해시를 기록하며 이전 단일
`fallback_lora` 형식도 지원한다. 중복 계열, 모호한 계열과 0 또는 유한하지
않은 기본 강도는 거부한다. `negative_embeddings`는 명시된 파일과 토큰을
사용하며 재실행 시 토큰을 중복 추가하지 않는다. 네이티브와 Python은
선택된 파일의 정체성을 검사하고 모델 캐시에 반영한다.

```cpp
iiLocalDiffusion::NativeGenerationOptions options;
options.negativePrompt = "blurred text";
options.loras = {{"/absolute/path/custom.safetensors", 0.75f}};
auto result = iiLocalDiffusion::generateNativeImageWithOptions(request, options, cancelled);
```

### VAE 자동 폴백

기본 설치에는 VAE 폴백이 없다. 사용자가 명시한 VAE 또는 선택한 모델에
내장된 유효한 VAE를 사용하며, 필수 VAE가 없으면 오류를 반환한다. 별도로
선택한 카탈로그에 호환 VAE가 등록된 경우에만 폴백을 사용할 수 있다.
프리셋 요청의 오류는 필요한 VAE 또는 사용자 카탈로그를 지정하도록 안내한다.
로더는 모델 계열과 VAE 설정, 필요한 텐서의 이름과 형상을 확인하고 다른
잠재 공간의 VAE를 임의로 사용하지 않는다. `defaultModifiers=false`는
선택 카탈로그의 필수 디코더 폴백을 끄지 않는다.

Qwen Image, SDXL, FLUX.1, FLUX.2 및 Wan 등의 이전 리소스는 새 설치에
포함되지 않는다. 별도 카탈로그와 가중치를 마련할 경우 출처와 라이선스,
필요한 설정 및 텍스트 인코더를 호출자가 관리한다.

### 배포와 검증

`iiLocalDiffusion_GENERATION_RESOURCES`와
`iiLocalDiffusion_deploy_generation_resources(appTarget)`은 빈 기본 명세를
대상 실행 파일 또는 Apple 앱 번들에 배포한다. Android는 이 명세를 앱 전용
저장소로 복사하고 그 경로를 전달한다. 모델 가중치는 복사하지 않는다.
새 설치는 과거 설치된 알려진 번들 가중치 중 원본 SHA-256이 일치하는
파일을 제거하며, 수정된 파일과 사용자가 추가한 파일은 보존한다.

`EmptyPretrainedParametersTests`는 빈 기본 명세, 모델 비포함 설치와 기존
번들 정리의 범위를 검사한다. `GenerationDefaultsTests`와 네이티브 테스트는
별도로 선택한 사용자 카탈로그의 기존 호환성도 검사한다. 실제 모델 추론은
이 계약의 자동 검증에 포함하지 않는다.

## Transformers의 flat CLIP LoRA 호환

Transformers의 flat `CLIPTextModel`에는 `text_model` 하위 객체가 없지만 기존 SDXL LoRA에는 `text_encoder.text_model.encoder.*` 텐서와 alpha 키가 남아 있다. 이 조합은 Diffusers의 rank 검색 결과를 비워 `IndexError: list index out of range`로 로딩을 중단했다. SDK의 `lora_encoder_compatibility`는 해당 파이프라인의 로딩 호출 안에서만 텐서와 alpha의 `text_model` 접두사를 제거한다. 인코더 트리·가중치 값·alpha·LoRA 강도는 바꾸지 않으며, 여전히 중첩 구조인 `text_encoder_2`는 유지한다. 키 충돌은 오류로 처리하고 실패해도 로더를 복원한다. `EncoderCompatibilityTests`는 두 구조·alpha 보존·충돌·예외 복원을 검사한다. 실제 기본 LoRA의 메모리 절약형 SDXL 모듈 로딩 검증은 `build/quickgenerate-lora-meta-fixed.log`에 기록한다.
## 체크포인트 예측 방식과 프리뷰 단계

독립 SDXL 체크포인트는 JSON 메타데이터 없이 빈 `v_pred`와 `ztsnr` 텐서로 예측 방식을 표시할 수 있다. 로더는 검증한 텐서 헤더에서 `v_pred`를 읽어 v-prediction을 선택하고, `ztsnr`가 있으면 zero terminal SNR와 마지막 타임스텝에서 시작하는 trailing 간격을 적용한다. 충돌하는 예측 메타데이터는 거부하고 사용자가 명시한 스케줄러 설정은 유지한다. 파일명으로 예측 방식을 추측하지 않는다. 표시는 [ComfyUI SDXL 로더](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/supported_models.py), 노이즈 일정은 [Diffusers 스케줄러 안내](https://huggingface.co/docs/diffusers/main/en/using-diffusers/scheduler_features)를 따른다.

Diffusers와 네이티브 프리뷰 이벤트 모두 계속 증가하는 `sequence`를 포함한다. `step`과 `total_steps`는 현재 기본 생성 또는 Hires 보정 구간의 단계이며, 보정 구간에서 `step`이 1로 돌아가도 프리뷰를 버리지 않는다. Img2img의 scheduler에는 전체 일정이 남아 있을 수 있으므로 `total_steps`는 파이프라인의 실제 `num_timesteps`를 우선한다. 기본 10스텝과 strength로 선택한 보정 3스텝을 구분하여 모든 프레임을 수신한다.
