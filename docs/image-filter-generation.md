# 선택 영역 생성 필터 계약

생성 필터는 호출자가 소유한 RGBA 이미지와 같은 크기의 선택 커버리지를 입력으로
받는다. 커버리지 0은 선택되지 않은 픽셀이고 255는 완전히 선택된 픽셀이다.
0보다 큰 픽셀의 최소 축 정렬 사각형을 찾아 그 영역만 생성 입력으로 사용한다.
선택 영역이 없거나 입력 버퍼와 치수가 일치하지 않으면 생성 전 오류를 반환한다.

`ImageFilterGenerationRequest`는 이미지, 선택 마스크와 생성 설정의 소유권을 명시한다.
`MaskedImageConditioningBuilder`는 선택 사각형의 이미지·마스크를 추출해 네이티브
모델의 64픽셀 정렬 크기로 변환한다. 종횡비를 유지하도록 내부 여백을 두며 여백은
마스크에서 제외한다. 원본 좌표와 원래 커버리지는 유지한다. 생성 과정에서 사용할
데이터와 취소 권한은 호출자가 명시적으로 전달한다. 모델 입력의 최대 한 변은
호출자가 64의 배수로 지정하며 기본값은 4096이다. 모델 RGB로 변환할 때 투명한
원본은 호출자가 지정한 매트 색으로 합성하며 기본 매트는 검정이다.

`GenerationCapabilityResolver`는 전달받은 백엔드 기능 근거에서 인페인팅 또는
이미지 기반 생성 경로를 선택하고, 필요한 기능이 없으면 실패한다. 네이티브 실행은
적재된 모델의 실제 기능을 다시 확인한다. 인페인팅 모델에는 이미지와 마스크를 함께
전달하며, 일반 이미지 변환 모델도 선택 영역만 결과에 반영한다. 지원되지 않는
백엔드, 잘못된 입력과 취소는 성공한 이미지로 변환하지 않는다.

`GenerativeFilterExecution`은 준비된 요청을 기존 네이티브 생성 경로로 전달하며,
기존 엔진의 전역 모델 캐시 사용을 유지한다.
`GeneratedPatchNormalizer`는 출력 RGB를 원래 선택 사각형 크기에 맞추고 원본 선택
커버리지로 자른다. 결과는 원본 좌표 오프셋을 가진 직선 알파 RGBA 패치와 원본에
인코딩된 sRGB 공간에서 source-over 합성한 전체 RGBA 이미지이다. 선택 영역 밖의 전체 이미지 픽셀은 정확히
보존한다. 객체 간 순서와 데이터 연결은 호출자가 제어한다.

## C++와 Python 사용

C++ 호출자는 `<iiLocalDiffusion>`에서 `ImageFilterGenerationRequest`를 구성하고,
`MaskedImageConditioningBuilder`, `GenerativeFilterExecution`,
`GeneratedPatchNormalizer`의 `execute`를 차례로 호출한다. 성공 결과는 독립된 메모리를
소유하며 실패는 `std::expected`의 오류 문자열로 반환한다. 기능 판별기는 호출자가
제공한 기능 정보만 판별한다. 실행기는 적재된 엔진의 모델 종류를 다시 확인하며,
준비 후 원본·선택·매트 설정이 바뀐 요청은 거부한다. 이 경로는 단일 패스이며
Hires 옵션을 명시적으로 켠 요청은 거부한다.

`IILD_BUILD_IMAGE_FILTER_PYTHON`은 네이티브 호스트에서 기본 활성화되고 교차 컴파일은
기본 비활성화된다. Python은 `iild_image_filter` 모듈에 같은 다섯 객체를 노출한다.
RGBA와 마스크는 Python `bytes`로 전달하며 결과도 독립 소유한다. `CancellationFlag`는
호출자가 명시적으로 소유하고, 생성 중 다른 스레드에서 취소할 수 있다. 설치 경로는
Unix에서 `<prefix>/lib/iiLocalDiffusion/python`, Windows에서
`<prefix>/bin/iiLocalDiffusion/python`이다. Windows 호출자는 DLL을 찾도록 설치
`bin` 디렉터리를 Python DLL 검색 경로에 명시적으로 추가한다.

네이티브 모델 실행은 가중치, 지원 백엔드 및 충분한 자원이 필요하다. 자동 테스트는
가짜 백엔드와 합성 데이터로 전달·계산·오류 계약을 검증하며 실제 모델 품질을 증명하지
않는다. Python 회귀 테스트는 현재 CMake 구성이 빌드한 네이티브 라이브러리를 명시해
이전 빌드의 바이너리를 잘못 읽지 않는다. ONNX 모델과 런타임은 지원하지 않는다.
