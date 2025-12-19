// ============================================================================
// Exercise 5: Conway's Game of Life - 셀룰러 오토마타
// ============================================================================
//
// Game of Life는 간단한 규칙으로 복잡한 패턴을 만들어내는 셀룰러 오토마타입니다.
//
// 규칙:
// 1. 살아있는 셀이 2~3개의 이웃을 가지면 생존
// 2. 살아있는 셀이 2개 미만 또는 3개 초과 이웃을 가지면 사망
// 3. 죽은 셀이 정확히 3개의 이웃을 가지면 탄생
//
// 핵심 개념:
// - Ping-Pong 버퍼링 (더블 버퍼링)
// - 상태 업데이트 셰이더
// - 렌더링 셰이더
// - 토로이달 경계 조건 (화면 끝이 반대쪽과 연결)
//
// ============================================================================

// 격자 크기 (상수)
const GRID_WIDTH: u32 = 256u;
const GRID_HEIGHT: u32 = 256u;

// ============================================================================
// 셀 상태 버퍼
// ============================================================================
//
// Ping-Pong 버퍼링:
// - 프레임 N: src에서 읽고 dst에 쓰기
// - 프레임 N+1: dst에서 읽고 src에 쓰기 (역할 교환)
//
// 왜 필요한가?
// - 같은 버퍼를 읽으면서 쓰면 다른 스레드가 이미 업데이트된 값을 읽을 수 있음
// - 모든 셀이 "동시에" 업데이트되어야 하므로 분리된 버퍼 필요
//
@group(0) @binding(0)
var<storage, read> cell_state_src: array<u32>;  // 현재 상태 (읽기)

@group(0) @binding(1)
var<storage, read_write> cell_state_dst: array<u32>;  // 다음 상태 (쓰기)

// ============================================================================
// 렌더링용 출력 텍스처
// ============================================================================
@group(0) @binding(2)
var output_texture: texture_storage_2d<rgba8unorm, write>;

// ============================================================================
// 유틸리티 함수: 2D 좌표 → 1D 인덱스
// ============================================================================
//
// 토로이달 경계 조건:
// - x가 격자를 벗어나면 반대쪽으로 감싸짐
// - 예: x = -1 → x = GRID_WIDTH - 1
// - 예: x = GRID_WIDTH → x = 0
//
fn get_index(x: i32, y: i32) -> u32 {
    // 음수를 처리하기 위해 격자 크기를 더함
    let wrapped_x = ((x % i32(GRID_WIDTH)) + i32(GRID_WIDTH)) % i32(GRID_WIDTH);
    let wrapped_y = ((y % i32(GRID_HEIGHT)) + i32(GRID_HEIGHT)) % i32(GRID_HEIGHT);
    return u32(wrapped_y) * GRID_WIDTH + u32(wrapped_x);
}

// ============================================================================
// 유틸리티 함수: 이웃 셀 개수 세기
// ============================================================================
//
// 8방향 이웃을 확인:
// [NW][N][NE]
// [W ][C][E ]
// [SW][S][SE]
//
fn count_neighbors(x: i32, y: i32) -> u32 {
    var count: u32 = 0u;

    // 8방향 이웃 확인
    // 북쪽 행
    count += cell_state_src[get_index(x - 1, y - 1)];  // NW
    count += cell_state_src[get_index(x,     y - 1)];  // N
    count += cell_state_src[get_index(x + 1, y - 1)];  // NE

    // 같은 행
    count += cell_state_src[get_index(x - 1, y)];      // W
    // 중앙(자신)은 제외
    count += cell_state_src[get_index(x + 1, y)];      // E

    // 남쪽 행
    count += cell_state_src[get_index(x - 1, y + 1)];  // SW
    count += cell_state_src[get_index(x,     y + 1)];  // S
    count += cell_state_src[get_index(x + 1, y + 1)];  // SE

    return count;
}

// ============================================================================
// 메인 컴퓨트 셰이더: 셀 상태 업데이트
// ============================================================================
//
// 각 스레드가 하나의 셀을 담당하여 다음 상태를 계산합니다.
//
@compute @workgroup_size(16, 16, 1)
fn update(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let x = global_id.x;
    let y = global_id.y;

    // 격자 범위 체크
    if x >= GRID_WIDTH || y >= GRID_HEIGHT {
        return;
    }

    let idx = y * GRID_WIDTH + x;

    // 현재 셀 상태와 이웃 수 확인
    let current_state = cell_state_src[idx];
    let neighbors = count_neighbors(i32(x), i32(y));

    // ========================================================================
    // Game of Life 규칙 적용
    // ========================================================================
    //
    // 현재 살아있는 셀 (current_state == 1):
    //   - 이웃이 2~3개: 생존
    //   - 그 외: 사망 (과밀 또는 고립)
    //
    // 현재 죽은 셀 (current_state == 0):
    //   - 이웃이 정확히 3개: 탄생
    //   - 그 외: 계속 죽은 상태
    //
    var next_state: u32 = 0u;

    if current_state == 1u {
        // 살아있는 셀
        if neighbors == 2u || neighbors == 3u {
            next_state = 1u;  // 생존
        } else {
            next_state = 0u;  // 사망
        }
    } else {
        // 죽은 셀
        if neighbors == 3u {
            next_state = 1u;  // 탄생
        } else {
            next_state = 0u;  // 계속 죽음
        }
    }

    // 다음 상태 저장
    cell_state_dst[idx] = next_state;
}

// ============================================================================
// 렌더링 셰이더: 셀 상태를 텍스처로 변환
// ============================================================================
//
// 셀 상태(0 또는 1)를 시각적으로 표현합니다.
// - 살아있는 셀: 밝은 색 (흰색 또는 초록색)
// - 죽은 셀: 어두운 색 (검정색)
//
@compute @workgroup_size(16, 16, 1)
fn render(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let x = global_id.x;
    let y = global_id.y;

    if x >= GRID_WIDTH || y >= GRID_HEIGHT {
        return;
    }

    let idx = y * GRID_WIDTH + x;
    let state = cell_state_src[idx];

    // 색상 결정
    var color: vec4<f32>;
    if state == 1u {
        // 살아있는 셀: 밝은 초록색
        color = vec4<f32>(0.2, 0.9, 0.3, 1.0);
    } else {
        // 죽은 셀: 어두운 배경
        color = vec4<f32>(0.05, 0.05, 0.1, 1.0);
    }

    textureStore(output_texture, vec2<i32>(i32(x), i32(y)), color);
}
