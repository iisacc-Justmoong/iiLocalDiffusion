# 네이티브 이미지 생성

## 체크포인트 반복 읽기 금지 계약

Dreamscapes와 `iild-generate --backend local`이 사용하는 네이티브 이미지 워커는
생성 전에 선택된 원본 체크포인트 또는 승인된 Q8 사본을 익명 메모리에 상주시켜야
한다. 준비와 실제 생성 호출 모두 상주 진입점을 사용하고, 준비 결과가
`weight_storage=anonymous`가 아니면 생성하지 않는다. 익명 메모리 할당·읽기나
준비가 실패해도 파일 기반 실행으로 자동 전환하지 않는다.

한 모델의 유효한 상주 수명 동안 기본 확산, Hires 보정, 텐서 구간 퇴거와 재배치,
같은 컨텍스트의 다음 요청 때문에 그 체크포인트를 다시 읽어서는 안 된다. GPU
가중치가 퇴거되더라도 재준비의 원본은 보관된 익명 메모리여야 한다. 명시적인
런타임 해제, 모델 또는 구성 요소 변경, 프로세스 종료 후 재시작은 새로운 적재를
허용한다. 초기 모델 적재와 메타데이터 확인, 선택된 Q8의 최초 변환·검증된 캐시
재사용은 별도 작업이다. Q8 변환은 호출자가 허용한 경우에만 수행하며 원본을
수정하지 않는다.

이 계약은 애플리케이션이 체크포인트를 반복해서 읽지 않는다는 뜻이다. 운영체제는
익명 메모리를 압축하거나 스왑할 수 있으므로 모든 물리 디스크 I/O가 0이라는
보장은 아니다. 기존의 명시적 비상주 C++ API와 파일 기반 스트리밍 경로는 이
워커 계약의 대상이 아니며, 그 경로를 워커의 폴백으로 사용해서는 안 된다.

`NativeCheckpointNoRereadCpu`, `NativeCheckpointNoRereadMetal`,
`NativeCheckpointNoRereadMetalPrivate`는 합성 Safetensors와 Q8 GGUF를 실제
네이티브 모델 관리자에 적재한 뒤 소스 파일을 0으로 바꾸고 52 + 18회 계산한다.
각 회차에서 계산용 가중치를 퇴거해도 결과가 보존되어야 한다. 파일 기반 대조군은
손상을 반드시 검출해야 하며, 대조군의 기존 매핑도 교체해 운영체제 캐시가 실패를
숨기지 못하게 한다. 상주 원본은 런타임이 보유한 익명 버퍼와 일치해야 한다.
공유 Metal에서는 정렬된 합성 F32·Q8 텐서가 최초 준비와 매 퇴거 후 익명
원본의 주소를 직접 참조해야 한다. 익명 원본을 유지하면서 별도 GPU 버퍼에
복사하도록 강제한 대조군도 주소 불일치로 거부해야 한다. 비공유 Metal은 별도
버퍼를 사용할 수 있다.
Metal 검사에는 CPU에 가중치를 보관하고 Metal에서 계산하는 혼합 배치도 포함한다.
공유·비공유 Metal 각각에서 원본·Q8 텐서의 GPU 작업 버퍼를 매번 퇴거하고
CPU 원본에서 다시 준비한다. 계산 백엔드와 호환되는 직접 참조나 복사를 허용하며,
파일 기반 대조군은 손상을 검출해야 한다.
macOS에서는 이 반복 계산 동안 테스트 프로세스의 해당 파일에 대한 `open`, `read`,
`pread`, `mmap`, `fopen`, `fread` 호출도 감시해 결과에 사용되지 않는 중복 읽기나
재매핑을 검출한다. 감시는 파일 경로와 하드 링크에 공통인 장치·inode를 기준으로
하며 각 호출의 의도적인 대조 접근이 실제로 감지되는지 먼저 확인한다.
`NativeImageTests`, `NativeResultTests`, `NativeMobileResultTests`는 워커의
준비 실패 차단과 Q8 C ABI의 상주 준비·재사용을 별도로 검사한다. macOS의
`BuildFixtureLayoutTests`는 세 검사의 등록, 실행 대상과 비공유 Metal 설정이
누락되지 않았는지도 확인한다. CPU 검사는 Unix, Metal 검사는 Apple에서 등록된다.
이 합성 검사는 전체 모델 추론, Windows 실행, 출력 품질이나 1시간 성능을
증명하지 않는다. macOS의 접근 감시는 열거한 사용자 공간 함수에 한정되며 직접
커널 호출이나 기존 파일 매핑의 모든 페이지 폴트를 추적하는 감사는 아니다.

이 검사들은 체크포인트 로더, 가중치 배치·퇴거, Q8 준비, 워커 브리지 또는 모델
수명을 변경할 때의 필수 회귀 게이트이다. 해당 플랫폼에서 등록된 검사가 실패하거나
건너뛰어지면 통과로 간주하지 않는다. 테스트를 삭제하거나 저장 방식 판정을 완화해
실패를 숨기지 않는다. 지원 장치가 없는 환경과 등록되지 않은 플랫폼은 별도로 보고한다.

`generateNativeImageWithReport`는 요청의 너비·높이·스텝 중 0으로 지정된
항목만 `nativeImageParameterDefaults`의 선택 모델 기본값으로 채운다. 0이 아닌
값과 시드·프롬프트는 변경하지 않는다. `resolveNativeImageDefaults`로 실행 전
같은 해석을 수행할 수 있다. 기존 요청·결과 구조체와 기존 생성 진입점의 ABI는
유지하며 0의 특수한 의미는 새 보고서 진입점에만 적용한다.

보고서는 원래 요청을 해석한 값과 실행한 모델별 단계를 분리한다. 각 단계는
고정 네이티브 엔진이 정렬과 시드·샘플러 해석을 마친 직후의 1차·Hires 캔버스,
단계 수, 실제 시드, 샘플러·스케줄러와 각 패스의 실제 시그마 배열, CFG, Hires 설정,
이미지 기반 단계의 강도, 사용한 네거티브 문장·LoRA와 Q8 캐시 사용 여부를 보존한다. 이미지 기반
단계 수와 시그마는 강도에 따른 스케줄 절단 이후에 기록한다. Hires도 별도로
스케줄을 구성하므로 제출된 보정 단계 수가 아닌 실제 시그마 배열의 단계 수를
기록한다. 난수 요청 시
요청 시드와 엔진이 뽑은 실제 시드는 다를 수 있다.
다중 모델 패키지는 실행한 단계별로 기록한다. 생성 실패 또는 취소를 성공한 이미지로
취급하지 않으며 이 보고서는 이미지 품질이나 모델 호환성을 보증하지 않는다.

일반 CPU 버퍼는 이를 직접 지원하는 백엔드에서만 실행한다. 공유 메모리 Metal에서는
익명 메모리에 유지된 원본의 정렬된 가중치를 별도 Metal 버퍼로 가져와 같은 물리 메모리를
참조할 수 있다. 단순히 CPU 버퍼를 Metal에서 실행하는 것은 아니다. 로더는 가장 많은
텐서 바이트가 Metal 정렬 경계에 놓이도록 파일 전체의 메모리 시작 위치에 여유를 두며
파일 내용과 텐서 정밀도는 바꾸지 않는다. 범위를 벗어나거나 정렬되지 않은 텐서,
비공유 Metal 및 다른 백엔드는 기존 복사·스테이징 경로를 사용한다. 직접 가중치를
변경하는 LoRA가 있으면 원본을 보호하기 위해 가져오지 않는다. 가져온 Metal 버퍼와
원본의 수명을 함께 관리하고 GPU 예산에도 반영한다. 익명 메모리는 운영체제가 압축하거나
스왑할 수 있으므로 직접 참조만으로 물리 디스크 접근이 없다고 보장하지 않는다.
상주 가중치와 퇴거 가능한 가중치는 수명별로 나누어 가져온다. 분할 GPU 버퍼 또는
CPU 대체가 필요한 연산은 기존 배치를 유지한다.

`NativeMappedMetalStorage`와 `NativeMappedPrivateStorage`는 GGUF와 정렬되지 않은
Safetensors 픽스처에서 CPU·Metal 실행, 공유 메모리 주소, 복사 대안, 원본 제거 후의
반복 실행과 정확한 산술 결과를 검증한다. 이 합성 검사는 실제 모델의 속도나 품질을
증명하지 않는다.

CPU 폴백이 섞이는 그래프에서는 제자리 연산과 뷰가 공유하는 원본 버퍼의 호환성도 검사한다.
호환되지 않는 실행 위치가 섞이면 해당 버퍼를 공유하는 연산들을 모두 지원하는 백엔드에 함께 배치한다.
입력 복사만으로는 제자리 출력의 버퍼가 이동하지 않는 ggml 스케줄러 결함을
`native-inplace-backend-compatibility.patch`로 보완하며, 이미 호환되는 배치는 유지한다.
`NativeMixedBackendStorage`는 Metal 가중치와 CPU 전용 연산 사이의 제자리 연산,
공유 뷰, 크기가 달라지는 그래프 재사용의 버퍼 호환성과 실제 계산값을 검증한다.

BF16 산술 미지원 기기에서도 가중치 저장과 reshape/view/transpose/permute는 실행 커널을 요구하지 않는다.
`native-metal-storage-ops.patch`는 이 메타데이터 연산을 산술 지원 검사보다 먼저 처리하여
Metal에 저장된 BF16 가중치를 CPU 폴백으로 복사할 수 있게 한다. BF16 GPU 산술은 계속 거부한다.
`NativeLegacyMetalStorage`는 테스트 프로세스에서만 A12Z의 관측된 기능 제한을 적용하고,
BF16 저장·뷰 지원과 CPU 행렬곱의 정확한 결과를 확인한다.

Flash Attention이 요청되었으나 주 GPU에서 미지원이면 CPU 지원 여부를 검사해 같은 연산을 유지한다.
`native-cpu-flash-attention.patch`는 이 경우 전체 어텐션 점수 행렬을 만들지 않도록 한다.
Anima의 1024×1856 내부 캔버스에서는 7,424개 토큰과 16개 헤드의 점수 행렬만 약 3.29 GiB이므로,
CPU 폴백에서도 메모리 절약형 연산을 유지해야 한다. 해상도·스텝·샘플러는 변경하지 않는다.
`NativeLegacyMetalStorage`는 CPU Flash Attention의 실제 결과를 확인하고, 같은 토큰 수의
그래프에 제곱 크기 중간 텐서가 생기지 않는지 검사한다. 네이티브 내부 헤더를 사용하는 소비자는
고정 엔진과 동일한 `GGML_MAX_NAME=160`을 전달받아 텐서 구조체의 레이아웃을 일치시킨다.

기본 설치는 임베딩과 LoRA를 자동 적용하지 않는다. 호출자가 별도로 선택한 [리소스 카탈로그](generation-defaults.md)는 수정자를 제공할 수 있으며, `generateNativeImageWithOptions()`는 커스텀 네거티브 문장·LoRA·리소스 위치를 받는다. 기존 요청/결과 구조체 ABI는 유지한다.

기본 LoRA 선택은 SDXL에 고정하지 않는다. 엔진이 확인한 SD1/SD2/SD3/FLUX.1/FLUX.2/Qwen Image/Z Image 계열을 `fallback_lora` 또는 `fallback_loras` 명세와 대조한다. 명시적 `options.loras`가 있으면 기본값을 대체하며 각 LoRA의 강도를 그대로 엔진에 전달한다. 번들 명세는 빈 기본 LoRA 목록을 사용하며, 사용자 명세에 등록할 때는 계열별 호환 파일이 필요하다. `NativeResultTests`는 7개 계열의 기본값 전달·명시적 대체·중복 계열 거부를 실제 네이티브 어댑터와 C API 대역으로 검증한다.

## 출력 크기와 오류 처리

Anima 패키지의 주 모델과 텍스트 인코더, Qwen Image VAE는 원본 텐서 이름과
패키지 매핑을 기준으로 식별한다. 주 모델이 별도 네임스페이스에 있으면 함께 준비한다.
명시적 구성 요소가 내장 구성 요소보다 우선하며, 준비된 파일은 사용자 지정 작업
디렉터리에만 무결성을 검사해 생성한다. 취소와 모호한 구성은 추론 전에 처리하고
원본은 수정하지 않는다. 헤더 식별과 준비는 실제 생성 성공을 보장하지 않는다.
인덱스로 분할된 Anima 주 모델과 인코더는 전체 그룹을 복원하여 전달한다. 새 패키지의
그룹 표기와 기존 패키지의 체크섬 검증된 내장 인덱스를 사용하며 복원 시 각 텐서와
샤드 해시를 확인한다. MOSS 분할 구성 요소도 같은 인덱스로 식별·복원되지만
실행에는 별도의 호환 백엔드가 필요하다. 메인 모델과 중복 제거된 샤드도 인덱스에
포함해 복구한다. 관련 검사는 합성 텐서와 테스트 엔진을 쓴다.
공통 Python 워커도 패키지의 원본 인덱스 경로로 Anima 변환기와 누락된 인코더·VAE를
준비하고 `--components` 또는 `--vae`에 명시된 사용자 선택은 유지한다. 생성 기록에는
원본 패키지와 준비된 변환기를 함께 기록하며, 원본 식별자가 바뀌면 게시 전에 중단한다.
`prepareNativeImagePackage`는 구성 요소별 SHA-256을 검사하고 200ms 간격으로 준비
진행률을 전달하며, 구성 요소별 명시적 경로와 취소·일시 정지를 존중한다.
`generateNativeImageWithResidentPackage`는 빠른 생성의 기존 해상도·Hires·CFG 기본값을
변경하지 않고 준비된 구성 요소를 네이티브 컨텍스트에 전달한다. 작업 디렉터리의
여유 공간은 추출이 필요한 구성 요소의 크기만큼 필요하다. 가중치 캐시를 포함한
작업 디렉터리의 수명과 정리는 호출자가 관리한다.

네이티브 이미지 경로는 파일명 대신 제한된 크기의 safetensors 헤더와 텐서 형상으로
명백한 비호환 입력을 검사한다. MOSS Image 변환기는 현재 네이티브 엔진에서 지원하지
않으므로 SD 버전 판별 오류 대신 실제 모델 계열과 필요한 구성 요소를 보고한다.
INT8 Comfy 양자화가 확인되면 이 네이티브 엔진이 아닌 호환 양자화 경로가 필요함을
알린다. 자동 라우터의 별도 MOSS Diffusers 경로는 검증된 INT8 ConvRot을 처리한다.
독립 LoRA·VAE·ControlNet과 잘린 헤더 또는 파일 범위를 벗어나는
텐서도 해당 입력의 문제로 반환한다. 판별할 수 없는 다른 계열은 기존 엔진에 전달하여
새 아키텍처의 지원을 임의로 차단하지 않는다. 헤더가 64 MiB 검사 예산을 초과하지만
선언된 길이가 파일 범위 안에 있으면 손상으로 판정하지 않고 엔진에 판별을 위임한다.

빠른 생성의 파라미터 기본값 조회도 같은 입력 검사를 먼저 수행한다. 명백히 비호환이거나
읽을 수 없는 모델은 VAE 엔진에 넘기지 않고 공통 기본값을 유지하며, 실제 생성 요청에서는
구체적인 입력·호환성 오류를 반환한다. `NativeResultTests`와 모바일 대역은 이 기본값
조회가 비호환 모델에 대해 VAE 판독을 호출하지 않는지 검사한다.

병합 메타데이터가 합성 어댑터 매핑을 기록한 경우 그 개수는 출처가 주장하는 사실로만
보고한다. 이는 파일 손상이나 생성 실패의 직접 원인으로 단정하지 않으며, 모델 품질 또는
호환성의 증명이 아니다. 원본 가중치는 수정하지 않는다. 헤더 검사 결과도 텐서 전체의
무결성이나 실제 생성 성공을 보증하지 않는다. `NativeDiffusionTests`는 접두어별 MOSS,
양자화, 병합 기록, 잘린 데이터, 구성 요소와 유사하지만 다른 텐서 구조를 검사한다.

`NativeGenerationRequest.width/height`는 최종 출력 크기이다. 기존 생성 진입점과 V1 C 브리지는 각 변을 절반으로 나눈 값을 1차 생성에 전달한다. 예를 들어 1024×1024 요청은 512×512 생성 → Lanczos 확대 → VAE 재인코딩 → 강도 0.35의 재확산 → 1024×1024 디코딩으로 실행한다. 고정 stable-diffusion.cpp의 내장 Hires 기능을 사용하므로 별도 모델·패키지·네트워크가 필요하지 않다. 기본 보정 요청 스텝은 `max(1, floor(steps * 0.35))`이며 실제 샘플러 콜백이 실행 스텝을 보고한다. 로딩만 하는 `prepareNativeImageModel`은 두 생성 단계를 실행하지 않는다.

구성요소별 로딩을 지원하는 `generateNativeImageWithComponents`의 C++ `NativeModelComponents`와 `NativeAdvancedControls`는 Hires가 기본으로 켜져 있으며 `hires=false`로 단일 패스를 선택한다. V2/V3 C 브리지는 ABI를 유지하므로 호출자가 `hires=1` 또는 `hires=0`을 명시한다. Python 네이티브 워커는 별도 업스케일러가 없어도 기본 활성값을 브리지에 전달하고 `--no-hires-fix`를 보존한다. CLIP·T5·LLM·VAE 경로, CFG와 내장 guidance를 개별 지정한다. 모델별 자동 판별, 분리 가중치, 출력 명세와 사용법은 [백엔드 라우팅](backend-routing.md)에 정리되어 있다.

정지 이미지 출력의 각 축은 64~4096픽셀의 8픽셀 배수로 요청할 수 있다. 이는 입력 검증 범위이며 모든 모델과 기기에서 해당 크기의 메모리를 확보할 수 있다는 보장은 아니다. ControlNet·IP-Adapter 입력의 별도 크기 제한은 그대로 적용한다.

각 단계의 내부 캔버스는 엔진의 모델 배수에 맞게 올림된다. 따라서 1024×1368 요청의 1차 입력은 512×684이고 UNet 캔버스는 512×704이다. 최종 캔버스 1024×1408을 Hires로 완성한 후 상하 20픽셀씩 제거하여 정확히 1024×1368을 반환한다. 최소 64픽셀 요청 등에서는 내부 정렬 때문에 1차 캔버스가 수학적인 절반보다 클 수 있다. VAE 메모리 정책은 최종 캔버스를 기준으로 정한다. 최종 잘라내기 자체에는 추가 보간이 없다. 잘못된 크기·채널·개수·빈 결과, 보정 실패·취소·제한 시간 초과는 완성 이미지로 반환하지 않는다.

SDXL 내장 VAE의 `using Conv2D scale 0.031`은 엔진 경고이다. 경고만으로 생성 실패를 판정하거나 결과 검증 오류를 이 문구로 덮어쓰지 않는다. 실패는 해당 작업의 구체적인 사유와 실제 ERROR 수준의 엔진 기록을 제공하며, 크기 불일치는 예상·반환 크기를 표시한다. `IILD_NATIVE_DIAGNOSTICS=1`에서는 경고도 계속 진단 로그에 남는다.

`NativeResultTests`는 실제 SDK 어댑터를 제어 가능한 upstream C API fixture와 연결한다. 네 가지 비정사각형 기본 비율·정사각형·양축 올림의 정확한 RGB 픽셀과 행 간격, 경고 뒤 성공, 실패 사유, 잘못된 크기·채널·개수·빈 출력 거부, 결과 메모리 및 콜백 정리를 검사한다. 실제 모델 추론은 별도 실기 검증으로 수행한다.

### iOS VAE 렌더링

iOS 빌드는 고정 엔진의 모듈 배치 기능에 `backend="vae=cpu"`를 전달한다. VAE 연산과 가중치는 CPU에 두고 디노이저는 기존 자동 선택으로 Metal을 사용한다. VAE 타일 분할, 선택한 내장 또는 계열별 폴백 VAE, 스텝·출력 해상도·취소 계약은 유지한다. macOS의 모듈 배치는 변경하지 않는다. 별도 호출 인자나 새 라이브러리가 필요하지 않으며, CPU 디코딩은 기기에 따라 렌더 시간을 늘릴 수 있다.

명시적 백엔드는 upstream의 자동 메모리 배치를 비활성화하므로 `params_backend="te=disk,diffusion=disk,vae=cpu"`도 함께 지정한다. 텍스트 인코더와 디노이저의 가중치는 기존 mmap 파일에서 필요한 구간을 읽고 GPU 예산에 따라 회수·재적재할 수 있게 한다. 이를 생략하면 이전 구간의 GPU 가중치가 회수 불가능한 상태로 누적되어 디노이징 중 메모리 예산을 초과할 수 있다. 디스크 배치는 가중치를 재양자화하거나 새 파일에 쓰는 기능이 아니며 기존 Q8 사본 선택 계약과 독립적이다.

iOS에서는 GPU와 CPU가 메모리를 공유하므로 GPU 예산을 Metal 권장 작업 세트의 60% 이하로 제한한다. 앱의 남은 메모리에서도 최소 1.5GiB 또는 40% 중 큰 값을 남긴다. 두 제약 중 작은 값을 256MiB 단위로 내리며, 실제 남은 메모리가 0이면 계속 로딩을 거부한다. 관측된 iPhone 15 Pro Max의 자원 값에서는 3GiB가 된다. 이는 기기 모델명이나 고정 3GiB 상한에 의존하지 않으며 더 큰 자원을 가진 기기에서는 예산도 증가한다. 엔진의 구간 분할·가중치 회수가 이 예산을 따르고 이미지 크기·스텝·정밀도는 바꾸지 않는다. `NativeCachePolicyTests`는 관측된 기기 값·낮은 메모리·0 응답·상위 용량을 검사하고, `NativeMobileResultTests`는 이 예산이 실제 C API에 전달되는지 검사한다. 진단 로그의 정책 이름은 `ios-cpu-vae-headroom`이다.

이는 iPhone에서 관측된 VAE 디코딩 중 Metal 명령 버퍼 실패와 GPU 복구의 영향을 피하기 위한 실행 배치다. `command buffer ... status 5`는 Metal의 실패 상태이며, 그 숫자만으로 메모리 부족이나 GPU 타임아웃을 판정하지 않는다. VAE 이전의 Metal 실패나 시스템 전체 GPU 장애에 대한 재시도 기능은 아니다. 실패한 네이티브 컨텍스트는 기존 정책대로 폐기한다.

`NativeMobileResultTests`는 실제 어댑터를 iOS 정책으로 별도 컴파일하여 CPU VAE 배치·가중치 배치·타일링 및 모든 출력·취소·캐시·계열별 VAE 회귀를 검사한다. `NativeResultTests`는 데스크톱 자동 배치를 함께 검사한다. `NativeVaeFallbackTests <작업 폴더> <resources/vae> --decode-portrait`는 공식 SDXL VAE와 실제 CPU 엔진으로 1024×1856 타일 디코딩을 수행하고 완전한 유한 RGB 출력을 검사한다. 앱과 같은 엔진 초기값(타일 중첩 0.5)을 사용하며, 최대 메모리는 `/usr/bin/time -l` 등 해당 운영체제의 프로세스 측정 도구로 함께 확인할 수 있다. 합성 잠재값을 사용하는 이 검사는 실제 iPhone의 전체 모델 생성 검증과 구분한다.

근거: [고정 엔진의 모듈별 백엔드 배치](https://github.com/leejet/stable-diffusion.cpp/blob/d04e8950c1ec8d30248cbe996682b3182fb1adf6/docs/backend.md), [Apple 명령 버퍼 상태](https://developer.apple.com/documentation/metal/mtlcommandbuffer/status?language=objc).

## VAE 마운트 검증과 자동 최적화

네이티브 SDXL·Qwen Image RGB·FLUX.1·FLUX.2는 VAE 접두어 한 개만으로 마운트를 승인하지 않는다. 실제 엔진의 인코더·디코더 파라미터 전체와 파일의 텐서 이름·크기를 비교한다. 정상 내장 VAE는 유지하며, 누락·불완전·형상 불일치는 명시적으로 선택한 카탈로그에 호환 VAE가 있는 경우에만 해당 VAE로 교체한다. 기본 설치에는 VAE가 없다. 다른 잠재 공간의 VAE로 대체하지 않는다. 검사는 가중치를 적재하지 않는 메타데이터 검사이며 파일 정체성이 바뀔 때 다시 수행한다. `NativeVaeFallbackTests`는 정상 전체 구조, 단일 텐서, 누락된 디코더, 잘못된 텐서 크기, 두 접두어와 네 계열을 검사한다.

`NativeVaePolicy.hpp`의 `adaptive-sdxl-v1` 정책은 SDXL 작업 예산의 1/3 이내에서 16~64 잠재 픽셀 타일을 고른다. 32×32에서 측정한 약 480 MiB 작업 공간을 512 MiB로 올림하고 면적 비례로 보수적으로 추산한다. 3 GiB 예산에서는 40×40, 2.25 GiB에서는 32×32이며 중첩 0.5를 유지한다. 작은 캔버스 전체가 들어가면 타일을 분할하지 않아 지역별 정규화와 attention 차이를 피한다. 이 추산은 전체 프로세스 RSS 한도나 iPhone에서의 측정값이 아니다. Qwen·FLUX 등에는 측정하지 않은 SDXL 메모리 모델을 적용하지 않는다.

Krea 2는 관리 메모리 예산이 12 GiB 이상이면 잠재 타일 64와 중첩 0.5를 사용하고,
그보다 작으면 기존 타일 32를 유지한다. 1024×1024 디코딩의 타일 수는 49개에서
9개로 줄어든다. 큰 타일을 선택한 경우 Hires 인코딩도 잠재 타일 64 이내로 제한한다.
타일 크기는 지역 정규화와 어텐션의 문맥을 바꾸므로 픽셀이 기존 타일과 같다고
보장하지 않는다. 이 예산 조건은 전체 메모리 사용량의 상한이나 모든 기기의 성공을
보장하지 않는다. `NativeVaePolicyTests`와 `NativeVaeSafetyTests`가 저예산 폴백과
실제 인코딩 타일 경계를 검사한다.

2026-12-15에 메모리 32 GiB의 Apple M1 Max에서 iisacc Standard Artwork Model의
1024×1024 단일 이미지, 기본 52단계와 18단계 고해상도 보정, CFG 4.5, seed 1234를
빈 캐시에서 시험했다. `IILD_MODEL_VALIDATION=metadata`와 자동 Q8을 사용하고
Dreamscapes 검증 빌드를 함께 실행했으며, 프로세스 시작부터 PNG 저장까지 실제 시간은
55분 09.89초였다. 18,594,995,584바이트 Q8 사본의 최초 준비는 824.01초,
상주 모델 로딩은 473.23초, 네이티브 생성은 2007.64초였다. 최종 VAE 디코딩은
Metal에서 9구간·278.21초였고 프로세스의 최대 메모리 점유량은 22,959,703,200바이트였다.
고해상도 보정 중 프로세스 I/O를 20초간 표본 측정한 구간에는 디스크 읽기와 페이지인
증가가 없었다. 이는 해당 기기·부하·모델과 관측 구간에 한정된 결과이며 전 구간의
I/O나 다른 기기의 처리 시간을 보장하지 않는다.

같은 기기의 별도 빈 캐시 시험에서 Dreamscapes 네이티브 생성 큐와 실제 워커, 격리된
Society 게시 및 결과 보존까지 포함한 1024×1024 요청은 57분 12.38초였다. 상세 조건과
적용 한계는 [Dreamscapes 생성 절차](../../../Product/Dreamscapes/docs/GenerationProcess.md)를
참고한다.

설치 앱의 최초 Q8 변환 시험에서는 버튼을 누르기 직전부터 PNG 게시까지
59분 54.553초였고, 완료 표시는 1시간 9.270초까지 확인됐다. 완료 표시가 실제로
나타난 정확한 시각은 기록되지 않아 최초 변환 포함 GUI 완료가 1시간 이내였는지는
판정할 수 없다. 측정은 별도 소켓의 수정된 Society 데몬을 사용했다.

같은 기기의 설치된 Dreamscapes 0.3.5와 iiLocalDiffusion 0.6.3에서는 기존 Q8
사본을 새 워커에 적재해 기본 52단계와 고해상도 보정 18단계를 실행했다. 1024×1024
한 장을 요청한 시각부터 PNG 게시 관찰까지 48분 2.041초, 실제 앱의 완료 표시를
관찰하기까지 48분 14.937초였다. 출력 PNG에 Q8 캐시 적중과 혼합 정밀도가 기록됐다.
이 값은 최초 Q8 변환을 포함하지 않으며 완료 표시는 관찰 시각의 상한이다. 시험은
실제 계정과 별도 소켓의 수정된 Society 데몬을 사용했다. 기존 개발 데몬이 사용된
일반 실행은 보기 전용으로 열려 기본 연결의 정상 동작을 증명하지 않는다.
기본 확산과 보정 각각의 관측 표본에서 누적 읽기량은 거의 증가하지 않았지만,
단계 전환기의 I/O와 운영체제 스왑을 포함한 전 구간의 원인을 확정한 것은 아니다.
상세 조건과 결과는 Workspace의 `SDK/iiLocalDiffusion/resources/outputs/verification/diffusion-performance-20261214/artwork-installed-app-cache-recheck-20261215.evidence.json`에 기록한다.

이후 기본 Society 소켓을 사용하는 설치 앱에서 같은 모델과 기존 Q8 캐시로 다시
시험했다. 새 워커의 적재를 포함해 PNG 게시 관찰은 43분 35.509초, 완료 화면 관찰은
43분 45.147초였다. 출력은 1024×1024 RGB이며 Q8 캐시 적중을 기록했다. 기본
`1/52` 이후부터 `47/52` 이전 표본 사이의 프로세스 읽기 증가는 344,064바이트,
보정 `1/18`과 `16/18` 관측에 가까운 표본의 차이는 81,920바이트였다. 각 구간의 페이지인
증가는 4회였다. 이는 파일별 연속 감시가 아닌 프로세스 자원 표본이다. 시험 당시
기본 Society 데몬은 소스 빌드 개발본이었으며 최초 Q8 변환 시간은 포함되지 않았다.
측정 근거는 Workspace의 `SDK/iiLocalDiffusion/resources/outputs/verification/diffusion-performance-20261214/installed-default-broker-run-8kvuv7h3/summary.evidence.json`에 보존한다.

설치 SDK에서 같은 Q8 파일을 직접 사용한 첫 기본 확산 단계 진단은 상주 저장과
Metal 확산 연산, CPU 보관 텍스트 가중치의 Metal 전송을 관찰한 뒤 정상 취소했다.
Metal 매핑 기록의 합계는 14,749.11 MiB이지만 중복·재매핑을 포함하는 이벤트
합계이므로 고유 가중치 크기가 아니다. 매개변수 버퍼 준비 기록의 합계는 7.03 MiB이며
계산 작업 공간과 CPU에서 Metal로의 스테이징은 이 합계에 포함되지 않는다. 이 진단은
전체 생성 시간·이미지 품질이나 이전 시험에서 관찰된 메모리 증가의 원인을 증명하지
않는다. 진단 기록은 Workspace의 `SDK/iiLocalDiffusion/resources/outputs/verification/diffusion-performance-20261214/q8-placement-first-step-ogijxs43/summary.evidence.json`에 보존한다.

타일을 사용하는 SDXL 이미지에서는 고해상도 보정 또는 이미지 입력을 인코딩할 때도 이 크기를 상한으로 사용한다. 기반 엔진은 기본적으로 인코딩 타일의 양쪽 변을 디코딩 타일의 두 배로 늘리므로, 그대로 두면 작업 면적이 네 배가 되어 위의 예산 추정이 어긋난다. 디코딩 타일과 겹침은 그대로 두며 다른 모델 계열과 직접 엔진을 사용하는 호출자의 기본값은 바꾸지 않는다. 더 작은 인코딩 타일은 메모리 요구를 줄이는 대신 경계 부근의 결과와 처리 시간에 영향을 줄 수 있고, 모든 메모리 부족이나 다른 엔진 오류의 해결을 보장하지는 않는다. 실패 시 엔진이 보고한 메모리 배치 경고는 확정 원인이 아닌 추가 맥락으로 오류 메시지에 보존한다. `NativeVaeSafetyTests`는 모의 VAE의 실제 인코딩 타일 크기와 기존 기본값을, `NativeResultTests`는 어댑터 인자와 경고 전달을 검사한다. 1024×1368 요청이 정렬된 1024×1408 캔버스에서도 잠재 타일 64의 인코딩 입력이 각 변 512픽셀 이내이고 전체 잠재 결과를 생성하는지 검사한다. 이 검사는 학습된 모델을 불러오거나 실제 이미지 생성을 수행하지 않는다.

SDXL의 Conv2D는 외부 VAE 파일이 float32여도 내부에서 fp16 활성값을 사용한다. 내장·외부 경로 모두 1/32 입력 스케일과 역스케일로 오버플로를 완화한다. 이 값은 SDXL 잠재 스케일 0.13025를 바꾸는 값이 아니다. VAE 입력의 NaN/Inf는 디노이징 오류로 즉시 중단하고, 출력의 NaN/Inf는 RGB 클램프 이전에 오류로 반환한다. 흰색·검은색·균일한 정상 이미지는 내용만으로 거부하지 않는다. `NativeVaeSafetyTests`와 `NativeVaePolicyTests`, 실제 어댑터 대역 테스트가 이 계약을 검사한다.

추가 모델이나 런타임 의존성을 도입하지 않고 고정 stable-diffusion.cpp와 기존 오프라인 Diffusers 검증 환경을 사용한다. float16 SDXL의 활성값 문제는 [SDXL VAE fp16 수정 모델의 원 저자 설명](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix)에 근거하며, 정상 내장 가중치를 이 다른 모델로 일괄 교체하지 않는다.

다음 검사는 실제 체크포인트의 내장 VAE 가중치를 독립적인 float32 Diffusers 디코더에 적재하고 동일한 합성 잠재값의 네이티브 RGB를 비교한다. 생성 모델의 인물 형태나 프롬프트 품질을 검증하는 테스트와는 구분한다.

```sh
cmake --build build --target NativeVaeDecodeProbe
reference/diffusers/.venv/bin/python tests/NativeVaeParitySmoke.py \
  --model /absolute/path/redLilyIllu_v10.safetensors \
  --probe build/NativeVaeDecodeProbe --output-dir resources/vae-parity \
  --tiles 0 32 40 48 64
```
검증을 마치면 필요한 결과를 보관한 뒤 이 실행이 만든 임시 리소스를 정리한다.

## 실행 계약

`Generation/NativeDiffusion.hpp`는 같은 프로세스에서 로컬 체크포인트를 읽고 RGB 바이트를 반환한다. 모델 다운로드·기기 연결·동기화·출력 저장은 수행하지 않는다. 소비 앱이 작업 스레드에서 호출하고 결과를 자신의 저장소에 게시한다. 기존 데스크톱 Python worker는 별도로 유지한다.

Krea2 분리형 denoiser는 접두사가 없는 원본/ComfyUI 텐서 이름과 `diffusion_model.`, `model.diffusion_model.`, `transformer.` 이름을 지원한다. 로더가 메모리 내 이름만 정규화하며 원본 체크포인트를 다시 쓰지 않는다. 텍스트 인코더와 VAE의 내장 이름 공간은 보존한다. 공식 Qwen3-VL 원본의 `model.language_model.` 텍스트 타워도 `model.`로 메모리 내 정규화한다. 부족한 Qwen3-VL-4B와 Wan2.1 VAE는 호출자가 명시적으로 선택한 카탈로그의 `fallback_llms`/`fallback_vaes`에서만 연결한다. 기본 카탈로그는 비어 있다. 선택된 외부 구성요소는 전체 필요 텐서의 크기와 Qwen4B의 2560차원·36층 규격을 확인한 뒤 마운트한다. 명시한 경로는 기본 리소스보다 우선하며, 내장 인코더가 부분적으로 존재하면 기본 인코더로 덮어쓰지 않는다. 필수 구성요소 연결은 `defaultModifiers=false`에서도 유지한다. Python native worker와 프로세스 내 C++ 경로가 같은 리소스 카탈로그를 사용한다.

`NativeKrea2NamesTests`는 분리형/완전형 이름과 잘못된 백업 이름 공간을, `NativeLlmConfigTests`는 누락·중복·잘못된 아키텍처·경로 이탈을 검사한다. `NativeVaeFallbackTests`와 `NativeVaeConfigTests`는 Wan의 실제 텐서·정규화 규격을 검사한다. 실제 모델 검증은 `NativeComponentMountIntegration <checkpoint> <resource-directory> <resource-output-directory>`로 원본 모델의 resident 준비와 캐시를 재사용한 128×128·1스텝 RGB 생성을 확인한다. 기본 CTest에 포함하지 않으며, 모델의 품질이나 기본 해상도에서의 생성 속도를 보증하지 않는다.

`IILD_ENABLE_NATIVE_DIFFUSION=ON`은 stable-diffusion.cpp의 `d04e8950c1ec8d30248cbe996682b3182fb1adf6` 및 해당 ggml 커밋을 빌드한다. iOS의 새 구성에서는 기본 ON이다. 체크포인트/토크나이저/텐서 실행을 직접 구현하는 대신 이 라이브러리의 C API를 사용한다. upstream은 활발히 변경되므로 커밋을 고정했다. 두 프로젝트는 MIT이고 고지문을 SDK에 설치한다. 서버·Web UI·WebP/WebM 및 RPC는 제외한다. Apple은 내장 Metal 코드를 사용하고 나머지 환경은 CPU를 사용한다.

한 번에 한 이미지를 실행하고 라이브러리의 전역 콜백 때문에 네이티브 호출을 직렬화한다. 모델 원본을 mmap으로 읽고 지원되는 실행 경로에서 다음 구간 프리페치를 사용한다. macOS에서는 Metal 권장 작업 세트에서 256 MiB를 제외한 값과 현재 사용 가능 메모리에서 여유 공간을 뺀 값 중 작은 값을 256 MiB 단위로 내림하여 관리 GPU 예산으로 사용한다. macOS의 여유 공간은 최소 768 MiB 또는 사용 가능 메모리의 1/6이며, iOS는 앞 절의 CPU VAE 메모리 여유 정책을 적용한다. iOS는 프로세스의 남은 한도, macOS는 현재 free+inactive 페이지를 조회한다. 전체 CPU 코어를 사용하며 Apple 작업 스레드는 생성 중 USER_INITIATED 우선순위로 실행하고 이전 우선순위를 복원한다. 이 예산은 전체 앱 메모리 상한이나 특정 iPhone에서 임의의 SDXL 모델이 실행된다는 보장이 아니다. 메모리 한계와 지원 체크포인트는 실제 기기로 별도 검증해야 한다. Diffusers 디렉터리는 현재 네이티브 API의 입력이 아니다.

취소는 호출 전·엔진 대기·텐서 로딩 사이·연산 구간 사이에서 확인한다. 취소되거나 결과가 손상되면 RGB를 반환하지 않는다. 프로세스 수명보다 짧은 호출자 데이터는 콜백이 끝날 때까지 유지해야 한다. `NativeDiffusionTests`는 취소·잘못된 크기·제한 시간 값·누락/잘못된 모델 거부를 검사하며 실제 모델 추론 증거는 아니다.

공식 근거: [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), [고정 C API](https://github.com/leejet/stable-diffusion.cpp/blob/d04e8950c1ec8d30248cbe996682b3182fb1adf6/include/stable-diffusion.h), [MIT 라이선스](https://github.com/leejet/stable-diffusion.cpp/blob/d04e8950c1ec8d30248cbe996682b3182fb1adf6/LICENSE).

2026-09-10: macOS와 iOS arm64 네이티브 빌드, 네이티브 기능 ON/OFF 계약 검사, Dreamscapes 설치 소비자 빌드를 검증했다. 실제 macOS 소비자에서 `redLilyIllu_v10.safetensors`의 512×512·20스텝 결과를 로컬 컨테이너에 게시하고 PNG를 검사했다. iOS는 빌드·번들까지이며 연결된 iPhone에서의 모델 적재·생성·메모리 한계는 아직 검증하지 않았다. `Product/Dreamscapes/build/society-local-generation/REPORT.md`에 실행 증거를 기록했다.

2026-09-11: `generateNativeImageWithProgress`는 Loading/Encoding/Denoising/Decoding을 구분한다. 기존 두 정수 콜백에는 실제 Denoising 이벤트만 전달한다. `cmake/patches/native-progress-cancellation.patch`는 고정 upstream에 단계 콜백과 중단 검사를 추가하며, 텐서 로딩 및 연산 구간 사이에서 취소를 확인한다. SDK 구성은 패치 적용 가능 여부를 검사하고 FetchContent 소스 경로 override에도 적용한다. 원본/패치의 충돌은 구성 오류이다.

`timeoutMilliseconds`는 기본 900000(15분), 양수이며 엔진 대기까지 포함한다. 취소 가능한 timed mutex로 전역 콜백 사용을 직렬화한다. 제한 시간 초과는 오류, 사용자 취소는 cancelled로 반환한다. 진행 중인 단일 파일 읽기·GPU 연산을 강제로 죽이지는 않는다. `IILD_NATIVE_DIAGNOSTICS=1`은 기기 진단용 upstream 로그를 stderr에 출력한다. 모델 경로 등 실행 정보가 포함될 수 있어 기본은 꺼져 있다.

취소 시 텍스트 인코더가 빈 텐서를 단언하는 upstream 경로를 피하기 위해, 로딩 스레드를 모두 join한 뒤 호출 스레드에서 스택을 해제한다. SDK 경계가 이를 cancelled 또는 제한 시간 오류로 변환한다. 컨텍스트 초기화 도중 해제도 보장한다. `IILD_NATIVE_TEST_MODEL=<absolute checkpoint> NativeDiffusionTests <absolute scratch directory>`는 실제 모델의 로딩·노이즈 제거 진입 취소 및 제한 시간을 검사한다.

2026-09-11 최종 실기기 검증: iPhone 15 Pro Max의 동일 체크포인트, 512×512·20스텝 로컬 생성이 294.647초에 완료되고 이미지 표시·Society 파일 저장을 확인했다. 로딩 중 취소는 시작 3초 뒤 요청하여 3.162초에 종료되었다. 네이티브 SDK 79/79 CTest와 OFF 빌드의 계약 검사도 통과했다. 이는 검증한 모델·기기 조합의 관측 결과이다.

## 디스크 및 메모리 캐시

기본 SDK 요청은 원본 체크포인트를 직접 읽는다. `q8CacheDirectory`에 절대 경로를 지정하면 기존 upstream 스트리밍 변환기로 Q8_0 GGUF 사본을 준비하며 VAE는 F16으로 유지한다. Dreamscapes iOS QuickGenerate는 이 경로를 기본으로 사용한다. Society App Group의 원본은 보존하며 네트워크 다운로드나 원본 덮어쓰기는 없다. 첫 변환에는 추가 시간과 디스크 공간이 필요하고, 이후에는 검증된 사본을 재사용한다. Q8은 같은 seed에서도 원본 정밀도와 픽셀이 달라질 수 있다.

데스크톱 네이티브 워커의 `--auto-q8`은 이 정밀도 변경을 명시적으로 허용한다.
Apple 기기에서 텍스트 인코더와 VAE가 내장된 Krea 2 단일 safetensors 체크포인트의
크기가 관측된 관리 메모리 예산을 넘으면 `--cache-dir`에 Q8_0 사본을 준비하고
그 사본을 익명 메모리에 적재한다. 이미 GGUF인 모델과 다른 모델 형식은 이 자동
변환의 대상이 아니다. 메모리 정보를 사용할 수 없는 플랫폼에서는 원본을 유지한다.
원본 파일은 수정하지 않으며, 캐시 적중 여부·Q8 사용 여부·변환 시간과 사본 크기는
생성 보고서의 `performance`에 남는다. 첫 변환에는 추가 저장 공간과 시간이 필요하다.
세션의 선택은 선행 적재와 생성 사이에 바뀌지 않는다. 별도 C++ 진입점
`generateNativeResidentImageWithQ8Cache` 및 `generateNativeResidentQ8ImageWithUpscaler`는
이 동작을 명시적으로 요청하며, 기존 원본 상주 진입점은 Q8 디스크 캐시를 계속 거부한다.
POSIX에서는 변환 전 임시 디렉터리를 소유자 전용으로 제한하고, 게시된 가중치와
캐시 메타데이터도 소유자만 읽고 쓸 수 있게 한다. 권한이 넓은 이전 캐시와 심볼릭 링크는
재사용하지 않고 안전한 새 사본을 준비한다.
캐시 파일은 숨김 이름으로 게시하여 파일 제공자의 자동 미리보기 대상에서 제외한다.
게시 직후 해당 파일에 대기 중인 미리보기 작업도 정리한 뒤 식별자를 기록한다.
이는 제공자가 추가한 속성 때문에 상주 적재가 원본 변경으로 오인하거나 다음 워커가
불필요하게 다시 변환하는 일을 막기 위한 것이다. 원본 변경 검사는 유지한다.
실제로 Q8 사본을 사용한 Krea 2 결과의 `fixture.krea2.precision`은
`q8_0_mixed`로 기록한다. 변환기는 일부 텐서의 원래 형식과 F16 VAE를 유지한다.
설치되는 `iild-generate.capabilities.json`의 `auto_q8` 값은 이 워커 인자와
네이티브 Krea 2 메모리 정책의 버전을 선언하며, 소비 앱은 워커를 실행하기 전에 확인할 수 있다.

캐시 키에는 변환기·규칙 버전과 원본 식별자가 들어간다. manifest와 GGUF 헤더, 원본과 사본의 파일 식별자를 확인하고 변환 후 원본을 다시 확인한 다음 파일과 manifest를 게시한다. 취소·실패 시 작업 소유의 임시 파일을 제거한다. Dreamscapes 워커는 `IILD_MODEL_VALIDATION=metadata`를 지정하므로 경로·크기·수정 시각과 지원 플랫폼의 파일 식별자·변경 시각을 사용한다. 이는 전체 파일의 암호학적 무결성 검사가 아니다. C++ 캐시에서 명시적으로 다른 검증 정책을 선택하면 전체 파일의 FNV-1a 내용 지문을 확인하며, 이 지문도 인증용 서명이 아니다. 원본 식별자나 사본의 검사 대상 헤더·식별자가 달라지면 사본을 다시 준비한다. `NativeDiskCacheTests`와 `NativeCachePolicyTests`는 프로세스 간 재사용, 원본 교체, 절단, 취소, 게시 및 식별 정책을 검사한다.

SDK는 성공한 최근 모델 하나의 컨텍스트·파일 매핑·백엔드가 유지하는 가중치와 실행 계획을 다음 생성에 재사용한다. 경로·크기·수정 시각과 POSIX 파일 식별자·변경 시각이 바뀌면 교체한다. 모델 전체를 매 요청 해시하지 않으며, 생성 중 파일 교체가 감지되면 결과를 폐기한다. 취소·시간 초과·실패는 부분 컨텍스트를 폐기한다. 서로 다른 요청은 기존 전역 엔진 잠금으로 직렬 실행한다.

`releaseNativeDiffusionCache()`는 명시적인 사용자 해제 또는 앱 런타임 종료 전용이다. 유휴 컨텍스트와 익명 메모리 원본 풀은 즉시 해제하며 실행 중이라면 현재 요청 종료 때 해제한다. 백그라운드 진입, 대기, UIKit 메모리 경고에는 호출하지 않는다. Resident 경로는 모델 원본을 런타임 수명 동안 유지하며, GPU 구간별 재배치는 이 메모리에서 수행한다. OS의 압축·스왑은 허용하지만 물리 RAM 고정이나 OS 강제 종료 후 복원은 보장하지 않는다. 상세 계약은 [runtime residency](resident-worker-performance.md)에 있다.

`native-mapped-upload.patch`는 dtype이 같은 mmap 텐서를 백엔드에 바로 전달하여 구간마다 대형 임시 CPU 버퍼를 할당·초기화·복사하지 않도록 한다. dtype 변환과 비매핑 입력은 기존 경로를 유지한다. 이 업로드 최적화 자체는 텐서 값을 바꾸지 않는다. 별도 Q8 준비 옵션 외 스텝·해상도·샘플러·VAE 타일 설정을 변경하거나 근사 스텝 캐시를 추가하지 않는다. 기존 MIT stable-diffusion.cpp/ggml 및 시스템 Metal/Foundation/pthread 외 새 의존성은 없다.

결과의 `modelCacheHit`, `memoryBudgetBytes`, `threads`, `modelLoadMilliseconds`, `generationMilliseconds`로 재사용과 실행 시간을 관측한다. load는 컨텍스트 준비, generation은 인코딩·샘플링·디코딩을 포함하며 파일 게시 시간은 앱 job 시각으로 별도 측정한다. 이 필드 추가 후 소비 앱도 재빌드해야 한다.

`NativeCachePolicyTests`는 메모리 여유·낮은 메모리와 동일 크기/mtime 파일 교체의 캐시 무효화를 검사한다. `NativeCacheIntegration <checkpoint>`는 실제 모델의 512×512·1스텝으로 균일색이 아닌 출력, 동일 seed의 첫 생성/캐시 재사용/해제 후 재생성 RGB 일치, 콜백 내부 해제의 비블로킹 동작과 다음 생성의 캐시 미적중을 검사한다. 실제 취소·제한 시간은 `IILD_NATIVE_TEST_MODEL`을 지정한 `NativeDiffusionTests`가 별도로 검사한다. 실제 모델이 필요한 수동 통합 실행이며 기본 CTest 숫자에 포함하지 않는다. 연결 iPhone 검증 증거는 Dreamscapes `build/quickgenerate-acceleration/REPORT.md`에 별도 기록한다.


버전 0.6.0은 Q8 요청·준비 단계·성능 필드를 포함하므로 ABI를 구분한다(SOVERSION 0.6). 이전 소비자는 기존 설치 이름을 유지하며 새 API를 사용할 앱은 0.6 헤더·라이브러리로 재빌드한다. iOS 소비자는 큰 체크포인트를 mmap하려면 Extended Virtual Addressing capability가 필요하다. Increased Memory Limit도 지원 기기의 한도를 늘릴 수 있지만, 런타임은 항상 실제 사용 가능 메모리를 조회한다. capability가 없거나 지원되지 않는 기기는 더 낮은 예산과 파일 읽기 경로를 사용한다.


`native-tensor-wakeup.patch`는 적재 진행률의 200ms 고정 폴링 대기를 작업 스레드 완료 알림으로 바꾼다. 긴 작업의 진행 갱신 빈도는 제한하지만 적재가 끝나면 즉시 진행한다. 수백 번의 짧은 구간 적재마다 200ms를 기다리지 않으며 취소 검사 전에 모든 읽기 스레드를 join하는 계약을 유지한다.

Apple의 upstream 코어 조회는 perflevel0만 반환하므로 A17 Pro에서 2개만 선택한다. SDK는 Apple에서 `hardware_concurrency()`도 반영하여 6개 CPU 코어를 작업에 제공한다. 실제 모델 통합 테스트의 선택적 두 번째 인수는 기존 RGB 기준 파일을 생성하거나 비교하여 최적화 전후 결과 일치까지 검사한다.

사용 가능 메모리가 0이라는 실제 iOS 응답은 미지원/알 수 없음과 구분하여 로딩을 거부한다. 종료 시 캐시는 나중에 초기화된 GPU 백엔드의 정적 소멸자보다 먼저 해제한다. 실제 모델 통합 테스트는 마지막 성공 컨텍스트를 유지한 채 종료하여 이 소멸 순서를 검사한다. `IILD_NATIVE_DIAGNOSTICS=1`은 캐시 해제와 모델 식별자 변경도 기록하며, 소비 앱의 메모리 경고 로그와 함께 캐시 미적중 원인을 구분할 수 있다.

`IILD_NATIVE_DIAGNOSTICS=1`과 `IILD_NATIVE_MAX_MEMORY_MIB=2048`을 함께 지정하면 새 컨텍스트의 관리 GPU 예산을 더 낮게 제한해 파일 페이지 캐시와의 경합을 비교할 수 있다. 실제 기기의 안전 예산을 초과할 수 없으며 512 MiB 미만·잘못된 입력은 무시한다. 기존 메모리 캐시에는 소급 적용하지 않으므로 별도 프로세스로 비교한다. 기본 실행에서는 이 진단 제한을 적용하지 않는다.

`native-metal-shared-upload.patch`는 공유 Metal 버퍼를 식별하는 작은 ggml 보조 함수를 제공한다. `native-mapped-upload.patch`의 같은 dtype 경로에서 공유 버퍼의 서로 다른 텐서 memcpy만 병렬 실행한다. GPU 전용 버퍼와 다른 백엔드는 기존 직렬 업로드를 유지한다. `NativeMetalSharedUpload`는 6개 작업자의 24개 텐서 쓰기·읽기 일치를, `NativeMetalPrivateBuffer`는 전용 GPU 버퍼가 병렬 경로에서 제외됨을 검사한다.

Q8 준비는 `Preparing` 단계이며 텐서 진행률을 denoising 스텝으로 표시하지 않는다. `native-conversion-cancellation.patch`는 변환 작업자의 텐서 전후에 중단을 검사하고 기존 실패 알림과 join 경로로 안전하게 종료한다. 요청 제한 시간에는 변환도 포함한다. `q8CacheUsed`, `diskCacheHit`, `modelBytes`, `preparationMilliseconds`로 첫 변환과 디스크 재사용을 구분하며 `modelCacheHit`는 메모리 컨텍스트 재사용만 의미한다. 동시 변환 시 각 요청은 독립 임시 폴더를 소유하며 디렉터리의 배타적 생성으로 이름 충돌을 해결한다. `NativeDiskCacheTests`는 캐시 적중, 손상, 원본 교체, 취소·실패, 동시 임시 폴더 및 원자적 게시를 검사한다. 실제 변환 취소는 `IILD_NATIVE_TEST_MODEL` 계약에 포함하고, `IILD_NATIVE_Q8_CACHE=<absolute build/cache>`로 실제 모델 통합 검증의 Q8 경로를 선택한다. lazy GPU 백엔드는 첫 추론 중 초기화되므로 프로세스 종료 캐시 해제 등록은 첫 성공 추론 이후에 한다.

Q8 변환은 읽기 전용 mmap을 사용하고, 작업자들의 예약된 출력 바이트를 256 MiB로 제한한다(한 텐서가 더 크면 그 텐서만 처리). 이는 변환 전체 RSS 한도가 아니며 원본 페이지·float 변환 임시 버퍼·GGML 출력의 추가 메모리를 확보하기 위한 제한이다. 기존 1 GiB 출력 예약은 모바일에서 이 추가 메모리와 경합한다. mmap 실패 시 upstream 파일 읽기 경로를 유지한다.

`native-thread-safe-logging.patch`는 병렬 변환의 공유 정적 로그 버퍼를 호출별 버퍼로 바꾼다. ggml의 이미 포맷된 메시지는 `%s` 인수로 전달한다. `NativeLoggingTests`는 8개 작업자의 16000개 긴 로그가 서로 섞이지 않는지 검사한다. 변환 중 예외도 GGML 임시 컨텍스트를 RAII로 해제한다.

`NativePreparationTests`는 약 1 MiB의 유효 safetensors 행렬 fixture를 생성하고 실제 upstream Q8 변환의 서로 다른 텐서 진행 시점에서 세 번 취소한다. 학습된 이미지 모델이나 GPU 추론 없이 작업자 join·부분 파일 제거·원본 보존·준비 시간 계측을 기본 CTest에서 검증한다.

정확한 RGB 재현을 검사할 때는 진단용 메모리 예산을 고정한다. 실제 Mac Q8 검사에서 서로 다른 3.75/5 GiB 예산의 출력은 달랐고, 2 GiB로 고정한 첫 생성·메모리 재사용·해제 후 재생성은 RGB가 모두 일치했다. 실행 계획의 메모리 분할이 바뀌는 조건에서 픽셀 단위 재현을 보장하지 않는다.

Qwen Image RGB·SDXL·FLUX.1·FLUX.2·Anima·Z-Image 체크포인트에 VAE가 없거나 내장 구조가 맞지 않으면 명시적으로 선택한 카탈로그의 호환 VAE만 연결할 수 있다. 기본 설치에는 폴백 가중치가 없다. 기존 함수에 새 인자를 전달할 필요가 없으며 `defaultModifiers=false`에서도 유지한다. `auto-mount-v2`는 입력 파일의 텐서 메타데이터로 모델과 VAE 계열을 판별하고 정상 내장 VAE를 보존한다. 외부 VAE의 설정과 전체 텐서를 컨텍스트 생성 전에 검증하며 설정 변경도 캐시를 무효화한다. SD1/2/SD3는 정상 내장 VAE를 사용할 수 있고, 누락 시 해당 리소스가 없다는 오류를 반환한다. 지원 범위 밖 모델은 검사 완료와 구별하며 임의의 VAE를 주입하지 않는다. [VAE 기본값과 패키지 계약](generation-defaults.md#vae-자동-폴백)을 참고한다.

## 실행 일시 정지

`generateNativeImageWithExecutionControl()`은 선택적인 `NativeExecutionControl`을 통해 동일한 네이티브 요청을 일시 정지하고 재개한다. 기존 요청/결과 구조체와 함수 ABI는 유지하며 별도 진입점과 설치 헤더를 추가했다. 실행 제어는 Qt/UIKit을 참조하지 않는다.

소비자는 OS 실행 권한을 잃기 전에 `setPaused(true)`, 복귀하면 `setPaused(false)`를 호출한다. 엔진의 기존 텐서 적재·연산 구간 경계에서 조건 변수로 대기하므로 이미 제출한 GPU 호출이 반환되기까지는 시간이 필요하다. latent·모델 컨텍스트·seed를 유지하며 작업을 재시작하지 않는다. 정지 시간은 추론 제한 시간에서 제외하고, 여러 적재 스레드가 동시에 기다려도 한 번만 계산한다. 정지 중에도 기존 취소 토큰을 확인하므로 취소/소비자 파괴가 대기에 갇히지 않는다. OS의 프로세스 종료나 메모리 회수 이후 복원은 제공하지 않는다.

`NativeResultTests`는 실제 어댑터와 제어된 C API로 연산 경계 대기, 제한 시간보다 긴 정지 후 같은 요청 완료, 정지 중 취소와 자원 해제를 검증한다. 백그라운드 GPU 실행 허용 여부와 앱의 OS 작업 등록은 소비자가 담당한다.
<a id="anima-desktop-worker-bridge"></a>

# Anima 데스크톱 작업자 브리지

`NativeImageBridge.hpp`는 SDK Python 작업자를 위한 버전 지정 C 요청/결과 경계를 노출한다. `iild_native_generate_v1`는 기존 네이티브 생성기와 캐시를 감싸며, RGB 저장소와 JSON 진단 정보는 `iild_native_free_v1`를 호출할 때까지 라이브러리가 소유한다. C++ 예외는 이 경계를 넘지 않고, 호환되지 않는 요청 크기는 거부하며, 진행 콜백에서 취소를 요청할 수 있다. `prepareNativeImageModel`은 프롬프트 인코딩·샘플링·PNG 생성 없이 동일한 검증된 컨텍스트를 유지하며, 첫 생성에서는 텐서를 지연 배치한다. 기존 요청/결과 구조체와 생성 진입점은 ABI를 유지한다. 새로운 외부 의존성은 필요하지 않다. C 브리지의 `timeout_milliseconds` 기본값은 0이다. 대형 이미지를 디코딩하는 데스크톱 작업은 15분을 넘을 수 있기 때문이다. 0은 C++ API의 최대 정수 예산에 대응하며, 양수 제한은 명시적으로 유지하고 취소 동작은 바꾸지 않는다. 브리지 테스트는 단위 테스트에서 15분을 기다리지 않고, 제한이 0인 경우와 짧은 양수 마감 시간을 설정한 경우에 동일한 지연 연산을 비교한다.

`NativeResultTests`는 준비 단계에서 샘플링하지 않는지, 10회의 연속 브리지 호출이 준비된 컨텍스트를 재사용하는지, RGB 크기와 네거티브 프롬프트가 보존되는지, 취소 시 실행을 정리하는지, 잘못된 ABI 크기에 오류를 반환하는지 검증한다. `NativeImageTests`는 텐서에 따른 라우팅, 미지원 옵션, 누락된 구성요소, 포그라운드 명령 뒤에 이어지는 10개의 순서 있는 작업자 요청, 출처와 전체 성공 또는 전체 실패 방식의 배치 게시를 검사한다. `DownloadedModelTests`는 오해를 유발하는 파일명으로 된 완전한 Anima 모델과 디노이저 전용 Anima 모델, 실제 VAE 전용 파일을 다룬다.

<a id="explicit-cpu-execution-for-background-tasks"></a>

## 백그라운드 작업에 대한 명시적 CPU 실행

`generateNativeImageWithBackend(request, NativeComputeBackend::Cpu, cancelled, progress, control)`는 모든 연산 모듈과 해당 매개변수 저장소를 CPU에 배치한다. `Automatic` 옵션은 기존 플랫폼 배치를 유지한다. 이 진입점은 기존 요청/결과/옵션의 레이아웃을 변경하거나 OS 실행 시간을 부여하지 않는다. 소비자는 적절한 백그라운드 작업을 확보하고 취소·만료 처리에 협조해야 한다. CPU 배치는 모델 로딩 전에 고정하므로, CPU 전용 OS 실행 권한 아래에서 GPU 연산을 제출하지 않는다. 메모리 내 모델 식별자에는 선택한 백엔드가 포함되며, 이를 변경하면 호환되지 않는 상주 상태를 제거한다. 디스크 모델 캐시의 바이트는 백엔드와 무관하므로 계속 공유한다.

`NativeResultTests`와 `NativeMobileResultTests`는 제어된 상위 공급 측 C API 결과를 사용하여 제품 어댑터를 컴파일한다. 전체 CPU 연산/매개변수 선택, 준비된 CPU 상태의 재사용, 자동/CPU 전환 시 상주 상태 제거를 검증한다. 런타임 성능과 OS 백그라운드 실행 권한은 별도의 기기 실행으로 검증해야 한다.


<a id="shared-model-storage-061"></a>

## 공유 모델 스토리지(0.6.1)

애플리케이션은 모든 가중치를 저장소 소유자의 컨테이너에 보관할 수 있다. 절대 리소스 디렉터리를 `NativeGenerationOptions::resourceDirectory`에 전달하고 `generateNativeImageWithOptions(request, options, backend, ...)` 오버로드를 사용하여 명시적인 CPU 백그라운드 배치를 유지한다. 이 동작은 전역 환경 변수를 변경하거나 리소스를 애플리케이션에 복사하지 않는다. 선택적인 스타일 리소스가 설치되지 않았다면 `defaultModifiers`를 비활성화한다. 유효한 내장 VAE는 계속 사용할 수 있다. 필수 외부 VAE는 명시적으로 제공한 리소스 디렉터리에서 계속 선택하고 검증한다. 리소스가 누락되어도 다른 애플리케이션의 패키지로 전환하지 않는다.

`NativeDiffusionTests`는 명시적인 CPU 배치가 패키지 기본값을 요구하지 않으면서 호출자 옵션·취소·잘못된 모델 거부를 유지하는지 검사한다. 기존 API와 구조체 레이아웃은 변경하지 않는다.

### CPU 작업 내부의 진행과 정지

명시적 CPU backend는 upstream `sd_set_backend_eval_callback`으로 16개 노드마다 실제 연산 완료를 관측한다. `NativeGenerationStage::Computing`의 step은 완료된 그래프 배치의 누적 수이며 total=0은 전체 수가 아직 알려지지 않았음을 뜻한다. 기존 enum 값과 요청·결과 구조의 ABI는 유지한다. 소비자는 이 이벤트를 진행 보고와 비활동 제한 시간에 사용하되 denoising 스텝으로 표시하지 않는다. 이 경계에서 pause/cancel을 검사하고 작업 종료 시 전역 콜백을 제거한다. timer 기반의 가짜 진행 보고는 사용하지 않는다. NativeResultTests와 NativeMobileResultTests는 두 CPU 실행의 진행·캐시 재사용·콜백 해제를 검사한다.

## 메모리 상주 모델 로딩

`generateNativeImageWithResidentWeights()`는 원본 정밀도를 유지하는 Society 호스트용 진입점이다. Dreamscapes 생성 큐에서 자동 Q8 조건이 성립하면 위의 별도 Q8 상주 진입점을 사용한다. 대형 체크포인트를 사전에 해시하느라 같은 볼륨을 한 번 더 읽지 않도록 파일 메타데이터로 캐시 정체성을 판별하고, 큐가 모델 로딩 단계에 진입하면 선택한 원본 또는 Q8 사본을 한 번 순차적으로 읽어 프로세스의 익명 메모리 버퍼로 전부 복사한다. 이후 텐서 로더는 그 버퍼만 참조한다. 복사가 끝나면 모델 파일 핸들을 닫으며 추론 중 해당 모델 파일을 다시 읽지 않는다. 원본 정밀도 진입점은 Society 드라이브의 Q8 디스크 캐시를 생성·이전·참조하지 않는다. 익명 메모리는 OS가 메모리 압박에 따라 압축하거나 스왑할 수 있지만, 앱은 스왑 파일 위치나 정책을 강제하지 않는다. 스왑 공간이 부족하거나 OS 메모리 압박이 심하면 앱이 종료될 수 있으며, 대형 모델의 적재 가능성을 보장하지 않는다. 선택한 파일이 외장 볼륨에만 있다면 최초 RAM 적재 전송은 그 볼륨을 읽어야 하며, 이는 물리적으로 피할 수 없다.

이 모드는 Q8 디스크 캐시를 거부하고 ZIP 가중치 및 아카이브 `.iildmodel`의 디스크 추출, 익명 메모리 할당/읽기 실패 때 디스크 스트리밍으로 폴백하지 않는다. 아카이브 모델은 먼저 압축을 푼 디렉터리로 준비해야 한다. 일반 경로의 GPU 배치 메모리 예산이 낮아도 상주 모드의 적재를 사전 차단하지 않으며, 익명 메모리 할당/페이지 적재를 실제 시도한 뒤 실패를 반환한다. 익명 메모리는 OS가 압축하거나 스왑할 수 있고 앱은 별도 스왑 파일이나 외장 볼륨을 생성·지정하지 않는다. 일반 진입점의 기존 메모리 거부 정책은 유지된다. 대용량 모델은 전체 원본과 실행 중 필요한 가중치·작업 버퍼가 함께 메모리 압박을 일으킬 수 있으므로, OS 스왑에 의존하는 경우 생성 성능이 크게 낮아질 수 있다. 실제 대형 체크포인트 실행은 이 메모리 영향과 스왑 여유를 별도로 측정해야 한다.

`NativeBulkReadTests`는 resident 버퍼가 원본 파일 절단 및 삭제 이후에도 완전한 데이터를 제공하는지, `NativeResultTests`는 진입점의 플래그 전달과 Q8 디스크 캐시의 사전 거부를 검사한다.

## 실제 latent 기반 라이브 프리뷰

`generateNativeImageWithPreview`는 기존 요청·결과 구조와 함수 ABI를 유지하는 별도 진입점이다. 선택적 `NativePreviewCallback`은 실제 denoised latent의 RGB 투영을 전달하며 `PREVIEW_PROJ`를 사용해 매 단계 VAE 디코딩과 추가 모델 로딩을 피한다. 샘플링 데이터·난수·최종 이미지에는 영향을 주지 않는다. RGB를 소유하는 `NativeGenerationPreview`에는 최대 512×512 크기, 요청 전체의 sequence와 현재 pass의 step/total이 포함된다. Hires의 첫 단계에서도 sequence는 증가한다. 콜백은 작업 스레드에서 호출되며 엔진 전역 콜백은 실행 잠금 안에서 등록·해제한다.

C 경계 `iild_native_generate_with_preview_v1`의 RGB 버퍼는 콜백이 반환할 때까지만 유효하다. Python worker는 이를 복사해 원자적 PNG와 `IILD_PREVIEW` 이벤트를 발행하며, prepare-only 호출은 프리뷰와 이미지를 만들지 않는다. 모델에 대응하는 엔진 투영이 없으면 프리뷰를 지어내지 않는다. 기존 Diffusers VAE 프리뷰 경로는 유지한다. `NativeResultTests`와 `NativeMobileResultTests`는 기본/보정 pass의 실제 테스트 픽셀·콜백 수명과 CPU/GPU 선택을 검사한다. `NativeImageTests`는 프리뷰 파일과 단계 리셋을 검사한다.

데스크톱 worker에 `IILD_WORKER_PROGRESS=1`을 전달하면 최초 체크포인트 전체 해시 읽기가 `IILD_MODEL_PROGRESS`로 실제 읽은 바이트 수를 보고한다. 해시 캐시 적중 시 재읽기나 가상의 진행 이벤트를 만들지 않는다. `InferenceCacheTests`가 이 계약을 검증한다.


## Krea2 img2img와 자동 샘플링

단일 Krea2 참조 이미지는 `init_image`로만 전달한다. 일반 Krea2 체크포인트에서 참조 토큰을 동시에 주입하면 upstream의 `krea2_ostris_edit` 프리셋이 활성화되므로, 학습 방식이 확인되지 않은 베이스 체크포인트에는 이 경로를 사용하지 않는다. Krea2의 여러 입력 이미지는 현재 거부하며, 다른 검증된 편집 모델의 순서 있는 참조 계약은 유지한다.

네이티브 자동 스케줄은 Python worker와 동일하게 Euler, 해상도 기반 `mu = .5 + (W/16 * H/16 - 256) * .65/6144`, 지수 이동 sigma 및 마지막 0을 사용한다. W/H는 64px 정렬된 내부 추론 크기이며, 요청된 최종 출력 크기와 중앙 크롭 계약은 유지한다. 명시적 sigma, 샘플러 및 고급 스케줄러 선택은 보존한다.

`nativeImageParameterDefaults(modelPath)`는 가중치를 적재하지 않고 텐서 메타데이터를 검사한다. 일반 Krea2의 빠른 요청에는 Raw 품질 기본값 52 steps와 native CFG 7을 반환한다. CFG는 제품 설정으로 7을 사용하며, 단계 수는 [Krea 공식 추론 설정](https://github.com/krea-ai/krea-2/blob/main/README.md)을 기준으로 한다. 파일명으로 Raw/Turbo 학습 변형을 추정하지 않는다. 고급 요청은 사용자가 제출한 steps/CFG를 유지한다.

Krea2 분류는 메타데이터 검사와 적재된 런타임의 `sd_get_model_family` 양쪽에 적용한다. 런타임이 `other`를 반환하면 img2img 전용 분기와 자동 스케줄이 우회되므로, `NativeRefinerSamplingTests`는 실제 엔진 소스를 컴파일하여 두 분류가 일치하는지 가중치 없이 검사한다.

`NativeResultTests`와 `NativeMobileResultTests`는 Krea2 입력의 중복 편집 조건 방지와 해상도별 sigma 전달, 기존 편집 모델의 다중 참조 유지, 다른 모델로 기본값이 유출되지 않는지를 검사한다. 실제 체크포인트 검증에는 `NativeVaeRoundTripProbe`로 RGB→VAE→RGB를 분리하고 `NativeImg2ImgSmoke`로 인코더·확산·디코더 전체를 실행한다. 두 도구는 interleaved RGB 파일을 사용하며, 자동 CTest에 대형 모델 실행을 추가하지 않는다. 전체 추론 도구의 마지막 선택 인자 `prompt.txt`는 UTF-8 원래 프롬프트를 그대로 읽는다. 입력 RGB 크기와 출력 크기를 별도로 지정하여 원본 첨부의 네이티브 리사이즈 경로도 검증할 수 있다.

## 업스케일러 호환성 계약

`Generation/NativeUpscaler.hpp`의 `Upscaler`와 호출별 세션을 통해 이미지
확대 구현을 인자로 전달한다. 내장 최근접·양선형·바이큐빅·Lanczos3 필터,
명시적으로 지정한 ESRGAN/RRDB·SRVGG·SwinIR 모델과 애플리케이션의 교체
가능한 구현이 같은 계약을 사용한다. 입력은 소유된 8비트 인터리브 이미지이며
너비·높이·채널과 바이트 수를 검증한다. 픽셀 필터는 1·3·4채널을 처리하고
모델 기반 제공자는 RGB만 받는다. 미지원 모델이나 옵션은 다른 방식으로 묵시적 대체하지 않는다.

호출자는 배율 또는 최종 치수, 반복 횟수, 출력 바이트 상한을 지정한다.
배율을 생략하거나 0으로 지정하면 세션의 기본값을 사용한다. 보간은 2배,
모델 기반 제공자는 선택된 모델의 고유 배율이며 실제 배율을 결과에 기록한다.
ESRGAN 구현의 모델 경로·CPU/자동 선택·타일 크기·스레드 수는 업스케일러
생성 시 지정한다. 모델은 요청된 시점에만 로드하고 세션 종료 시 반환하며,
모델 고유 배율과 요청 치수가 다르면 실패한다. RRDB는 `.safetensors`와
`.gguf`를, SRVGG·SwinIR 제공자는 `.safetensors`를 받는다. 단계별 진행 콜백과 취소는 호출자의 명시적
요청에 따라 동작하며 외부 엔진의 단일 계산 호출 중에는 그 호출이 반환된
뒤 취소를 반영한다. 결과에는 실제 실행한 단계와 치수를 기록한다.
Python에서도 같은 네이티브 경계를 통해 호출하고 다른 업스케일러 객체를
전달할 수 있다. 보간·SRVGG·SwinIR CPU 제공자와 외부 제공자 계약은 네이티브
확산 엔진을 빼고 빌드해도 사용할 수 있다. GPU 제공자와 RRDB 모델 제공자는 네이티브 확산
엔진이 필요하다. 후처리 외에도 아래의 별도 Hires 진입점에 제공자를 지정할 수
있다. 기존 생성 기본값과 기존 Hires 모델 선택은 그대로 유지된다.

### 호출 예시

다음 예시는 생성 결과를 호출자가 지정한 업스케일러에 넘긴다. 생성된
`rgb`를 소유권 이동하므로 생성 API의 모델과 샘플링 기본값은 변경되지 않는다.

```cpp
#include <Generation/NativeDiffusion.hpp>
#include <Generation/NativeUpscaler.hpp>

using namespace iiLocalDiffusion;
// generated는 성공한 generateNative... 호출의 NativeGenerationResult이다.
auto upscaler = makeEsrganUpscaler({"/models/upscaler.safetensors",
                                    UpscaleDevice::Cpu, 256, 4});
UpscaleOptions options;
options.scale = 4;                   // 선택한 모델의 고유 배율
options.passes = 1;
options.maxOutputBytes = 512ULL * 1024 * 1024;
auto execution = upscaleGeneratedImage(std::move(generated), *upscaler, options);
// execution.image, execution.passes, execution.details를 사용한다.
```

`makeInterpolationUpscaler(UpscaleFilter::Lanczos3)` 등은 별도 모델 없이
사용한다. 임의 크기는 `targetWidth`와 `targetHeight`를 함께 지정하며,
명시 치수는 한 번의 패스에서만 사용할 수 있다. 각 축은 원본보다 작을 수
없다. 배율은 각 패스에 적용되고 정수 픽셀로 반올림된다. 자동 배율은
모델을 연 뒤 첫 연산 전에 한도를 검사한다. 출력 바이트 상한은
각 출력 이미지에 대한 제한이며 입력·중간 버퍼·모델·GPU 메모리를 포함하는
전체 프로세스 메모리 상한은 아니다. 외부 Python 제공자는 전달받은 한도를
자체 연산 전에 준수해야 하며, 공통 함수는 반환 결과도 검증한다. 4채널
보간은 비프리멀티플라이 RGBA 각 채널을 독립적으로 처리한다.

```python
from native_upscaler import Image, NativeUpscaler, Options, upscale_image

# pixels는 호출자가 소유한 RGB8 바이트이다.
source = Image(width, height, 3, pixels)
upscaler = NativeUpscaler("lanczos3")
image, report = upscale_image(source, upscaler, Options(scale=2, passes=1))
```

Python 모듈은 설치된 `share/iiLocalDiffusion/reference/diffusers`에서 가져올
수 있다. 모델 기반 호출은 `NativeUpscaler("esrgan", model=path, device="cpu",
tile_size=256, threads=4)`를 사용한다. 타일 `0`은 타일링을 끈다. 이 백엔드의
타일 겹침은 현재 25%로 고정이다. 자동 장치 선택은 특정 GPU에서 실행되었다는
증거가 아니다. SRVGG와 SwinIR은 `NativeUpscaler("srvgg", model=path,
device="cpu")`, `NativeUpscaler("swinir", model=path, device="cpu")`로
선택한다. `"model"`은 텐서 이름으로 두 구조를 판별한다. 이름이나 확장자가
같다고 임의의 모델 구조가 호환되는 것은 아니다. 가중치 다운로드, 변환, ONNX
실행은 하지 않는다. 다른 구조는 애플리케이션이 별도의 `Upscaler`와
`UpscalerSession`을 제공해 연결한다. 세션의 `defaultScale()`을 재정의하면
호출자가 배율을 생략할 때 그 값을 사용한다. Python에서도 `upscale(image,
options, progress=...)`를 구현한 객체를 직접 전달할 수 있으며 제공자 전용
설정은 그 객체에 변경 없이 전달된다. Python 제공자는 자동 배율을 사용한
경우 실제 값을 결과 보고서의 `applied_scale`에 포함해야 한다. 내장 제공자는 모르는 설정을 거부한다.

예를 들어 Metal이 준비된 Apple 빌드에서는
`NativeUpscaler("swinir", model=path, device="metal", tile_size=256)`을 전달한다.
같은 설정 객체를 `hires_upscaler`로 지정하면 Hires에도 적용된다.

세션은 성공·오류·취소 시 파괴된다. 콜백은 완료된 패스마다 실행되고 `false`
또는 Python `False`를 반환하면 이후 작업을 취소한다. C++ `std::stop_token`도
지원한다. 모델 로드, 공유 엔진 잠금 대기 또는 외부 엔진 단일 계산은 도중에
강제로 중단하지 못하며 반환 직후 취소를 확인한다. 독립 업스케일의 진행
콜백은 엔진 잠금 밖에서 호출한다. Hires 제공자의 `open`·`process`는 생성
엔진의 잠금 안에서 호출되므로 그 안에서 이미지 생성을 재진입하지 않아야 하며,
재진입 요청은 오류로 거부된다. 합성 가중치를 이용한 테스트는 이 연결을 확인하지만 특정 공개
모델의 품질, 모든 가중치 변형 또는 실제 제품 사용을 보증하지 않는다.
엔진 계열의 공개 업스케일 경계는 [stable-diffusion.cpp 문서](https://github.com/leejet/stable-diffusion.cpp/blob/master/examples/server/api.md)를 참고할 수 있으며,
실제 지원 범위는 이 프로젝트에 고정된 엔진 버전을 기준으로 한다.

<a id="hires-provider"></a>

### Hires 제공자 연결

`generateNativeAdvancedImageWithUpscaler`는 `NativeAdvancedControls::hires`가
활성화된 요청에서 제공자와 `UpscaleOptions`를 받아 VAE 디코딩과 Hires
재인코딩 사이에 실행한다. 제공자의 결과 크기가 Hires 캔버스와 다르면
Lanczos3으로 한 번 재샘플링한다. `NativeHiresUpscalerReport`는 실제 제공자,
모델 설정, 패스별 치수·배율, 최종 캔버스와 재샘플링 여부를 담는다.
실패·취소 시 중간 이미지는 성공 결과가 아니며 콜백과 세션은 해제된다.

```cpp
NativeAdvancedControls advanced;
advanced.hires = true;
NativeModelUpscalerOptions modelOptions;
modelOptions.model = modelPath; // SRVGG 또는 SwinIR .safetensors
modelOptions.device = UpscaleDevice::Cpu;
modelOptions.threads = 4;
auto provider = makeNativeModelUpscaler(modelOptions);
UpscaleOptions upscaleOptions; // 배율 0: 모델 고유 배율
NativeHiresUpscalerReport hiresReport;
auto result = generateNativeAdvancedImageWithUpscaler(
    request, generationOptions, components, advanced, *provider, upscaleOptions,
    NativeComputeBackend::Cpu, cancelled, &hiresReport);
```

제공자 계약이 RGB8이므로 이 진입점은 중간 VAE 출력을 RGB8로 변환한 다음
재인코딩한다. 기존의 float 내부 Hires 경로와 수치가 동일하다고 가정해서는
안 된다. Hires 취소 토큰이나 기존 취소 플래그는 CPU 모델의 계산 경계에서
확인한다. 외부 제공자는 전달받은 `stop_token`을 직접 준수해야 한다. 기존
4배 ESRGAN Hires 경로도 남아 있다. C++에서는 위 진입점과 샘플링 설정 및
메모리 상주 가중치를 유지하는 `generateNativeResidentImageWithUpscaler`를
사용할 수 있다.

`iild_native_generate_hires_v1`은 V3 생성 요청과 V3 업스케일러 설정을 결합하고
실제 제공자·모델 설정·배율·패스·재샘플링 결과를 `hires_upscaler` 메타데이터로
반환한다. 생성 준비와 실제 생성은 별도 호출이며, Hires가 꺼진 요청에 제공자를
지정하면 오류가 발생한다. Python의 컴포넌트 인식 생성 경로에서도 같은 기능을 쓴다.

```python
from native_image import NativeEngine
from native_upscaler import NativeUpscaler, Options

upscaler = NativeUpscaler("swinir", model="/models/upscaler.safetensors", device="cpu", threads=4)
# args는 기존 컴포넌트 인식 생성 요청이며 native_v2가 True여야 한다.
image, metadata = NativeEngine().image(
    args, seed=42, hires_upscaler=upscaler, hires_options=Options(),
    hires_denoise_strength=0.35)
print(metadata["hires_upscaler"])
```

Python Hires는 `NativeUpscaler` 제공자를 받으며 기존의 독립 업스케일 함수는
호출자 정의 Python 제공자도 받는다. 컴포넌트 인식 생성 경로가 아닌 기존 V1 생성
요청과 통합 모델 다단계 요청에서는 Python Hires 제공자 주입을 지원하지 않는다.
기존 V1 기본값은 유지한다. 별도의 Diffusers Python Hires 함수도 제공자를
받으며 그 범위는 [Hires Fix](hires-fix.md#hires-provider-injection)에 적혀 있다.

### 모델 형식과 한계

`NativeModelUpscalerOptions`의 `architecture`는 `Automatic`, `SRVGG`,
`SwinIR` 중 하나이다. 자동 판별은 가중치의 텐서 이름을 사용하며, 인식한 미지원
구조와 누락 텐서·비연속 블록·비유한 값은 오류로 거부한다. SRVGG는 RGB
합성곱, PReLU/ReLU/기울기 0.1 LeakyReLU, 픽셀 셔플과 최근접 잔차를
지원한다. 기본 활성화는 PReLU이며 다른 활성화는 명시적으로 선택한다.

SwinIR은 RGB 초해상도를 대상으로 윈도·이동 윈도 어텐션, 상대 위치 편향,
MLP, 1-conv/3-conv 잔차, pixelshuffledirect, pixelshuffle, nearest+conv
출력 헤드를 구현한다. 기본 이미지 범위는 1, QK 스케일은 헤드 차원에 따른
기본값이며 `swinIRImageRange`, `swinIRQkScale`로 명시적으로 바꿀 수 있다.
이 값은 가중치만으로 판별할 수 없으므로 모델 설정과 일치시켜야 한다.
일반적인 교대 이동 윈도 구성을 전제로 하며, 가중치에 기록되지 않은 비표준
이동 설정은 지원하지 않는다. 저장된 상대 위치 인덱스는 표준 인덱스와 편향
테이블에 일치하는지 검사하며, 이동 윈도 마스크는 입력 크기에 맞게 다시 계산한다.
절대 위치 임베딩, 다운샘플 블록과 다른 텐서 형식은 거부한다. 입력의 reflect
padding 조건이 맞지 않으면 오류를 반환한다.
두 모델 모두 F32·F16·BF16 `.safetensors`를 F32 연산으로 실행한다.
`Automatic`은 CPU를 유지한다. `Cpu`, `Metal`, `DirectX`, `Vulkan`을 명시해
선택할 수 있으며 선택한 GPU를 사용할 수 없거나 필요한 연산을 제공하지 않으면
오류로 종료한다. GPU를 요청했을 때 CPU로 조용히 대체하지 않는다.
C 경계의 `iild_upscale_request_v1.cpu` 값은 기존 0(자동)·1(CPU)을 유지하며
SRVGG·SwinIR에 대해 2(Metal)·3(DirectX)·4(Vulkan)를 추가로 받는다.

GPU 모드에서는 합성곱과 SwinIR의 선형 투영을 선택한 GPU에 제출한다.
활성화·정규화·어텐션·픽셀 셔플과 CPU/GPU 사이의 데이터 변환은 CPU에서
실행하는 혼합 방식이다. 가중치는 해당 업스케일 세션의 GPU 메모리에 한 번씩
올리고 세션 종료 시 해제한다. `details`에는 `actual_device`, `gpu_adapter`,
`execution`, `gpu_convolutions`, `gpu_projections`가 기록된다. GPU 연산이 진행 중인
동안에는 그 연산이 반환된 뒤 취소를 반영한다. 가속은 장치와 작업 크기에 따라
달라지며 속도 향상을 보장하지 않는다.

`tileSize`는 입력 픽셀 단위의 타일 중심 크기이며 `0`은 전체 이미지 처리이다.
각 타일은 모델의 수용 영역을 포함하도록 자동 확장되고 SwinIR은 윈도 경계에
맞춰 정렬된다. 결과 보고서의 `tile_halo`와 `tile_alignment`는 적용한 값을
보여준다. 중심 영역만 결과에 복사하므로 인접 타일을 단순히 이어 붙이지 않는다.
모델이 깊거나 이미지가 작으면 확장된 타일이 전체 이미지에 가까워질 수 있다.
전체 입력과 최종 출력도 메모리에 유지되며 `maxWorkingBytes`를 충족해야 한다.

Metal은 네이티브 확산 엔진이 활성화된 Apple 빌드에서 사용할 수 있다. Vulkan은
타깃 Vulkan SDK와 셰이더 도구를 준비하고 `IILD_MODEL_GPU_VULKAN=ON`으로 빌드한다.
Windows DirectX 12는 해당 타깃의 네이티브 Dawn CMake 패키지를 `Dawn_DIR` 등으로
제공하고 `IILD_MODEL_GPU_DIRECTX=ON`으로 빌드한다. 이 경로는 Dawn의 네이티브
D3D12 하드웨어 장치를 선택하며 브라우저나 소프트웨어 어댑터를 사용하지 않는다. 다른 iiSDK 모듈에 대한
링크 의존성은 추가하지 않는다. 현재 각 백엔드의 첫 번째 GPU를 사용한다.
Dawn의 고정된 ggml 백엔드는 세션별 가중치·작업 버퍼를 반환한 뒤에도 공유
레지스트리와 논리 장치를 프로세스 수명 동안 유지한다. 실제 어댑터의 상세 이름은
이 백엔드에서 항상 보고되지 않는다.

```sh
cmake -S . -B build -DIILD_ENABLE_NATIVE_DIFFUSION=ON -DIILD_MODEL_GPU_VULKAN=ON
# Windows: provide the target-native Dawn package instead of enabling Vulkan.
cmake -S . -B build -DIILD_ENABLE_NATIVE_DIFFUSION=ON -DIILD_MODEL_GPU_DIRECTX=ON -DDawn_DIR=/path/to/Dawn
```

`threads`는 호출 스레드를 포함한 세션의 CPU 작업자 수이며, 추가 작업자는
명시적으로 요청했을 때만 생성되어 세션 종료 시 반환된다. `maxWeightBytes`는
입력 파일과 디코딩된 가중치 각각의 상한이다. `maxWorkingBytes`는 각 중간
텐서의 상한이며 프로세스 전체 메모리 상한은 아니다. Python 생성자에서는
`max_weight_bytes`, `max_working_bytes`, `srvgg_activation`,
`swinir_image_range`, `swinir_qk_scale`로 지정한다. 실제 이미지 범위와 각
블록의 QK 스케일은 결과의 `details`에 기록된다.

합성 F32·F16·BF16 가중치로 SRVGG의 합성곱·활성화·셔플·잔차와 SwinIR의
정규화·어텐션·위치 편향·이동 윈도·MLP·출력 헤드를 검증한다. 이 검사는
공개 학습 가중치의 실제 품질·성능을 검증하지 않는다. 모델 구조는
[SwinIR 원본](https://github.com/JingyunLiang/SwinIR/tree/6545850fbf8df298df73d81f3e8cba638787c8bd)과
[Real-ESRGAN 원본](https://github.com/xinntao/Real-ESRGAN/tree/a4abfb2979a7bbff3f69f58f58ae324608821e27)을
참고했다. 가중치 라이선스는 모델별로 확인해야 한다.

`NativeModelGpuTests`는 합성 가중치의 CPU 결과와 실제 선택한 GPU 결과를 비교하고
GPU 연산 횟수와 타일링을 확인한다. Vulkan 또는 DirectX를 빌드하면 해당 장치용
테스트도 등록되며 실제 실행에는 그 GPU가 필요하다. `NativeDawnRegistryTests`는
네이티브 Dawn의 반복·동시 세션에서 행렬곱과 합성곱을 확인한다. 한 운영체제의
성공 결과가 다른 운영체제나 GPU의 실행 성공을 뜻하지 않는다.

## 진행 관찰과 진단 출력의 실패

이미지와 영상 생성의 진행, 캐시 상태, 진단 통지는 부가적인 관찰 경로이다. 엔진의 C 콜백은 관찰자 예외를 경계 안에서 처리한다. 실패한 이벤트를 다시 보내지 않고 후속 이벤트를 계속 처리한다. 취소, 엔진 오류와 필수 결과 기록 실패는 각 생성 요청의 기존 오류 경로로 전달한다.

진단 출력이 연결된 파이프의 수신자가 사라지면 해당 출력만 실패한다. macOS에서는 출력 파일 설명자의 기존 파이프 보호 설정을 보존한다. 스레드 신호 마스크를 쓰는 구현에서는 호출 전부터 대기하던 신호를 소비하지 않는다. 프로세스 전체의 `SIGPIPE` 설정은 바꾸지 않는다.

`NativeTelemetryTests`, `NativeResultTests`, `NativeVideoResultTests`는 닫힌 파이프, 관찰자 예외, 이후 결과 처리를 합성 입력으로 검사한다.

---
수정: Codex (GPT-6) · 2026-12-15 00:25 KST · Metal 익명 가중치 직접 참조와 정렬 계약 기록
수정: Codex (GPT-6) · 2026-12-15 02:41 KST · 메모리 기반 Q8 준비와 Metal 배치 계약 기록
수정: Codex (GPT-6) · 2026-12-15 02:49 KST · Q8 파생 가중치 접근 권한 기록
수정: Codex (GPT-6) · 2026-12-15 02:57 KST · 워커 기능 선언 추가
수정: Codex (GPT-6) · 2026-12-15 04:35 KST · Krea 2 VAE 타일과 비공개 Q8 게시 계약 추가
수정: Codex (GPT-6) · 2026-12-15 05:31 KST · Artwork 모델의 빈 캐시 실측 조건과 결과 기록
수정: Codex (GPT-6) · 2026-12-15 06:48 KST · Q8 동시 준비의 임시 폴더 계약 기록
수정: Codex (GPT-6) · 2026-12-15 07:45 KST · Dreamscapes 큐와 게시까지의 실측 연결
수정: Codex (GPT-6) · 2026-12-15 10:31 KST · 체크포인트 반복 읽기 금지와 회귀 검사 계약 추가
수정: Codex (GPT-6) · 2026-12-15 10:51 KST · 검사 등록 게이트와 I/O 감사 범위 명확화
수정: Codex (GPT-6) · 2026-12-15 10:58 KST · macOS 체크포인트 파일 접근 계측과 검증 범위 추가
수정: Codex (GPT-6) · 2026-12-15 12:02 KST · 설치 앱의 Q8 재사용 실측과 기본 인증 경로 한계 기록
수정: Codex (GPT-6) · 2026-12-15 12:20 KST · 공유 Metal 원본 주소와 별도 복사 대조군 검사 기록
수정: Codex (GPT-6) · 2026-12-15 12:45 KST · CPU 저장·Metal 계산의 퇴거와 재읽기 회귀 검사 기록
수정: Codex (GPT-6) · 2026-12-15 12:53 KST · 최초 변환 포함 GUI 관측 한계와 실제 Q8 배치 진단 기록
수정: Codex (GPT-6) · 2026-12-15 13:46 KST · 기본 Society 연결의 설치 앱 실측과 단계별 읽기 표본 기록
수정: Codex (GPT-6) · 2026-12-26 00:10 KST · 네이티브 관찰 콜백과 진단 출력 장애를 생성 결과와 분리하는 규칙을 추가한다.

## 작성·변경 기록

- 변경: Codex | 2026-12-15T00:25:12+09:00 | 상주 가중치의 공유 메모리 수명과 검증 범위를 갱신한다.
- 변경: Codex | 2026-12-15T02:41:29+09:00 | 자동 Q8 선택, 원본 보존, 캐시 보고 및 Metal 배치 조건을 기록한다.
- 변경: Codex | 2026-12-15T02:49:12+09:00 | POSIX 임시·게시 캐시의 소유자 전용 권한과 재사용 조건을 추가한다.
- 변경: Codex | 2026-12-15T02:57:09+09:00 | 설치 워커의 자동 Q8 기능 선언을 기록한다.
- 변경: Codex | 2026-12-15T04:35:00+09:00 | Krea 2 VAE 타일 선택, 캐시 미리보기 경계 및 실제 정밀도 보고를 기록한다.
- 변경: Codex | 2026-12-15T05:31:44+09:00 | Artwork 1024×1024의 변환·적재 포함 실측과 관측 한계를 기록한다.
- 변경: Codex | 2026-12-15T06:48:00+09:00 | Q8 동시 준비의 독립 임시 폴더와 회귀 검사 범위를 기록한다.
- 변경: Codex | 2026-12-15T07:45:00+09:00 | Dreamscapes 실제 워커·게시 경로의 실측 근거를 연결한다.
- 변경: Codex | 2026-12-15T10:31:46+09:00 | 상주 원본의 수명, 재읽기 금지, 실패 정책과 양성·대조군 검사 범위를 기록한다.
- 변경: Codex | 2026-12-15T10:51:36+09:00 | 검사 등록 보호와 부수 I/O 감시의 한계를 명확히 한다.
- 변경: Codex | 2026-12-15T10:58:01+09:00 | 반복 계산 중 파일 접근을 감시하고 감시 자체를 대조하는 macOS 회귀 검사를 기록한다.
- 변경: Codex | 2026-12-15T12:02:04+09:00 | 설치 앱의 캐시 재사용 완료 시각과 실제 계정·기본 연결 범위를 기록한다.
- 변경: Codex | 2026-12-15T12:20:00+09:00 | 합성 F32·Q8 원본 직접 참조와 별도 GPU 복사 대조군의 검증 범위를 기록한다.
- 변경: Codex | 2026-12-15T12:45:13+09:00 | CPU 저장과 Metal 계산을 조합한 원본·Q8 퇴거 및 재읽기 대조군을 기록한다.
- 변경: Codex | 2026-12-15T12:53:38+09:00 | 최초 변환 포함 GUI 완료 관측 범위와 설치 SDK의 Q8 첫 단계 배치 진단을 기록한다.
- 변경: Codex | 2026-12-15T13:46:43+09:00 | 기본 Society 연결의 1024×1024 완료 시각과 기본·보정 단계 읽기 표본을 기록한다.
- 변경: Codex | 2026-12-26T00:10:52+09:00 | 네이티브 관찰 콜백과 진단 출력 장애를 생성 결과와 분리하는 규칙을 추가한다.
