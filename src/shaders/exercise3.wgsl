// ============================================================================
// Exercise 3: 이미지 프로세싱 - 그레이스케일 변환
// ============================================================================
//
// 이 셰이더는 컬러 이미지를 그레이스케일로 변환합니다.
//
// 핵심 개념:
// - 2D 워크그룹: @workgroup_size(16, 16)
// - 텍스처 읽기: textureLoad()
// - 스토리지 텍스처 쓰기: textureStore()
// - 2D 좌표 계산: global_invocation_id.xy
//
// 그레이스케일 변환 공식:
// ============================================================================
//
// 그레이스케일 = 0.299 * R + 0.587 * G + 0.114 * B
//
// 이 가중치는 인간의 눈이 각 색상에 다르게 반응하는 것을 반영:
// - 초록색(G)에 가장 민감 → 가장 높은 가중치 (0.587)
// - 빨간색(R)에 다음으로 민감 → 0.299
// - 파란색(B)에 가장 덜 민감 → 가장 낮은 가중치 (0.114)
//
// 이 공식은 NTSC/ITU-R BT.601 표준을 따릅니다.
//
// ============================================================================

// ============================================================================
// 입력 텍스처: 원본 컬러 이미지
// ============================================================================
//
// texture_2d<f32>: 2D 텍스처, 각 픽셀은 f32 형식
// 읽기 전용 - textureLoad()로 픽셀 값을 읽음
//
// 텍스처 vs 버퍼:
// - 텍스처: 2D/3D 이미지 데이터, 하드웨어 최적화된 샘플링
// - 버퍼: 1D 배열 데이터, 직접 인덱싱
//
@group(0) @binding(0)
var input_texture: texture_2d<f32>;

// ============================================================================
// 출력 스토리지 텍스처: 그레이스케일 결과
// ============================================================================
//
// texture_storage_2d<rgba8unorm, write>:
// - texture_storage_2d: 쓰기 가능한 2D 텍스처
// - rgba8unorm: 픽셀 포맷 (각 채널 8비트, 0~1 정규화)
// - write: 쓰기 전용
//
// 왜 스토리지 텍스처인가?
// - 일반 텍스처는 셰이더에서 쓰기 불가
// - 스토리지 텍스처는 textureStore()로 직접 쓰기 가능
// - compute shader에서 이미지 생성/수정에 필수
//
@group(0) @binding(1)
var output_texture: texture_storage_2d<rgba8unorm, write>;

// ============================================================================
// 그레이스케일 변환 셰이더
// ============================================================================
//
// @workgroup_size(16, 16, 1): 2D 워크그룹
// - 16 × 16 = 256개의 스레드
// - 이미지 처리에 적합한 2D 구조
// - 각 스레드가 하나의 픽셀을 처리
//
// 왜 16×16인가?
// - 256은 대부분의 GPU에서 효율적인 워크그룹 크기
// - 2D 배치로 공간적 지역성(locality) 활용
// - GPU 캐시 효율 향상
//
@compute @workgroup_size(16, 16, 1)
fn grayscale(@builtin(global_invocation_id) global_id: vec3<u32>) {
    // ========================================================================
    // 1단계: 텍스처 크기 확인 및 경계 검사
    // ========================================================================
    //
    // textureDimensions(): 텍스처의 크기(너비, 높이)를 반환
    //
    let dimensions = textureDimensions(input_texture);
    let coords = global_id.xy;  // vec2<u32>로 2D 좌표 추출

    // 경계 검사: 텍스처 범위를 벗어나면 처리하지 않음
    // 워크그룹 크기(16×16)가 텍스처 크기와 정확히 맞지 않을 수 있음
    // 예: 100×100 이미지 → 7×7 워크그룹 필요 (112×112 스레드)
    //     100~111번 스레드는 유효하지 않음
    if coords.x >= dimensions.x || coords.y >= dimensions.y {
        return;
    }

    // ========================================================================
    // 2단계: 원본 픽셀 읽기
    // ========================================================================
    //
    // textureLoad(texture, coords, mip_level):
    // - texture: 읽을 텍스처
    // - coords: 픽셀 좌표 (vec2<i32> 또는 vec2<u32>)
    // - mip_level: 밉맵 레벨 (0 = 원본 해상도)
    //
    // 반환값: vec4<f32> (RGBA, 각 0.0~1.0 범위)
    //
    let pixel = textureLoad(input_texture, coords, 0);

    // ========================================================================
    // 3단계: 그레이스케일 계산
    // ========================================================================
    //
    // Luminance (휘도) 계산:
    // - ITU-R BT.601 표준 가중치 사용
    // - 인간의 시각 특성을 반영한 가중 평균
    //
    // pixel.r, pixel.g, pixel.b로 RGB 채널 접근
    // pixel.xyz 또는 pixel.rgb로 한번에 접근 가능
    //
    let luminance = 0.299 * pixel.r + 0.587 * pixel.g + 0.114 * pixel.b;

    // 그레이스케일 픽셀 생성 (R=G=B=luminance, A=원본 알파)
    let gray_pixel = vec4<f32>(luminance, luminance, luminance, pixel.a);

    // ========================================================================
    // 4단계: 결과 저장
    // ========================================================================
    //
    // textureStore(texture, coords, value):
    // - texture: 쓸 스토리지 텍스처
    // - coords: 픽셀 좌표
    // - value: 저장할 픽셀 값 (vec4<f32>)
    //
    // 주의: 스토리지 텍스처만 textureStore 가능!
    //
    textureStore(output_texture, coords, gray_pixel);
}

// ============================================================================
// 보너스: 반전 필터
// ============================================================================
//
// 색상 반전: 흰색 ↔ 검정색
// 각 채널을 1.0에서 빼면 됨
//
@compute @workgroup_size(16, 16, 1)
fn invert(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let dimensions = textureDimensions(input_texture);
    let coords = global_id.xy;

    if coords.x >= dimensions.x || coords.y >= dimensions.y {
        return;
    }

    let pixel = textureLoad(input_texture, coords, 0);

    // 색상 반전 (알파는 유지)
    let inverted = vec4<f32>(
        1.0 - pixel.r,
        1.0 - pixel.g,
        1.0 - pixel.b,
        pixel.a
    );

    textureStore(output_texture, coords, inverted);
}

// ============================================================================
// 보너스: 세피아 필터
// ============================================================================
//
// 세피아 톤: 오래된 사진 느낌
// 특정 행렬을 적용하여 따뜻한 갈색 톤으로 변환
//
@compute @workgroup_size(16, 16, 1)
fn sepia(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let dimensions = textureDimensions(input_texture);
    let coords = global_id.xy;

    if coords.x >= dimensions.x || coords.y >= dimensions.y {
        return;
    }

    let pixel = textureLoad(input_texture, coords, 0);

    // 세피아 변환 행렬
    let r = min(1.0, 0.393 * pixel.r + 0.769 * pixel.g + 0.189 * pixel.b);
    let g = min(1.0, 0.349 * pixel.r + 0.686 * pixel.g + 0.168 * pixel.b);
    let b = min(1.0, 0.272 * pixel.r + 0.534 * pixel.g + 0.131 * pixel.b);

    let sepia_pixel = vec4<f32>(r, g, b, pixel.a);

    textureStore(output_texture, coords, sepia_pixel);
}
