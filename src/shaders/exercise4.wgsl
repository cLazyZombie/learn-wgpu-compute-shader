// ============================================================================
// Exercise 4: Prefix Sum (Scan) - 병렬 누적합
// ============================================================================
//
// Prefix Sum (또는 Scan)은 배열의 각 위치까지의 누적합을 계산합니다.
//
// 입력:  [1, 2, 3,  4,  5,  6,  7,  8]
// 출력:  [1, 3, 6, 10, 15, 21, 28, 36]  (Inclusive Scan)
//
// 또는:
// 출력:  [0, 1, 3,  6, 10, 15, 21, 28]  (Exclusive Scan)
//
// 핵심 개념:
// - Hillis-Steele 알고리즘 (work-efficient parallel prefix sum)
// - 다중 패스 알고리즘
// - 블록 간 동기화 패턴
//
// 왜 Prefix Sum이 중요한가?
// ============================================================================
//
// Prefix Sum은 많은 병렬 알고리즘의 기초입니다:
// - 병렬 정렬 (Radix Sort)
// - 스트림 압축 (Stream Compaction)
// - 히스토그램
// - 병렬 그래프 알고리즘
//
// 알고리즘: Hillis-Steele
// ============================================================================
//
// 단계별 진행 (8개 원소 예시):
//
// 초기:     [1, 2, 3, 4, 5, 6, 7, 8]
//
// 1단계 (offset=1):
//           [1, 1+2, 2+3, 3+4, 4+5, 5+6, 6+7, 7+8]
//         = [1, 3, 5, 7, 9, 11, 13, 15]
//
// 2단계 (offset=2):
//           [1, 3, 1+5, 3+7, 5+9, 7+11, 9+13, 11+15]
//         = [1, 3, 6, 10, 14, 18, 22, 26]
//
// 3단계 (offset=4):
//           [1, 3, 6, 10, 1+14, 3+18, 6+22, 10+26]
//         = [1, 3, 6, 10, 15, 21, 28, 36]
//
// log2(n) 단계 후 완료!
//
// ============================================================================

const WORKGROUP_SIZE: u32 = 256u;

// 공유 메모리: 워크그룹 내 데이터 공유
var<workgroup> shared_data: array<f32, 256>;

// 입력 데이터 (읽기 전용)
@group(0) @binding(0)
var<storage, read> input_data: array<f32>;

// 출력 데이터 (Prefix Sum 결과)
@group(0) @binding(1)
var<storage, read_write> output_data: array<f32>;

// 각 워크그룹의 합계 (블록 간 연결용)
@group(0) @binding(2)
var<storage, read_write> block_sums: array<f32>;

// ============================================================================
// 1단계 셰이더: 워크그룹 내 Prefix Sum
// ============================================================================
//
// 각 워크그룹은 자신이 담당하는 256개 원소의 Prefix Sum을 계산합니다.
// 워크그룹 간 연결은 다음 단계에서 처리합니다.
//
@compute @workgroup_size(256, 1, 1)
fn prefix_sum_local(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>
) {
    let tid = local_id.x;           // 로컬 스레드 ID (0~255)
    let gid = global_id.x;          // 전역 스레드 ID
    let data_len = arrayLength(&input_data);

    // ========================================================================
    // 1단계: 데이터 로드
    // ========================================================================
    if gid < data_len {
        shared_data[tid] = input_data[gid];
    } else {
        shared_data[tid] = 0.0;  // 범위 밖은 0으로 패딩
    }
    workgroupBarrier();

    // ========================================================================
    // 2단계: Hillis-Steele Prefix Sum
    // ========================================================================
    //
    // 각 단계에서 offset만큼 떨어진 이전 원소를 더함
    // offset: 1 → 2 → 4 → 8 → ... → 128
    //
    for (var offset: u32 = 1u; offset < WORKGROUP_SIZE; offset *= 2u) {
        // 현재 스레드가 더할 값 읽기
        // offset보다 작은 인덱스는 더할 대상이 없음
        var add_value: f32 = 0.0;
        if tid >= offset {
            add_value = shared_data[tid - offset];
        }

        // 모든 스레드가 읽기를 완료할 때까지 대기
        workgroupBarrier();

        // 더하기 연산 수행
        shared_data[tid] = shared_data[tid] + add_value;

        // 모든 스레드가 쓰기를 완료할 때까지 대기
        workgroupBarrier();
    }

    // ========================================================================
    // 3단계: 결과 저장
    // ========================================================================
    if gid < data_len {
        output_data[gid] = shared_data[tid];
    }

    // 각 워크그룹의 마지막 원소(워크그룹 합계)를 별도 저장
    // 이 값은 다음 워크그룹의 모든 원소에 더해져야 함
    if tid == WORKGROUP_SIZE - 1u {
        block_sums[workgroup_id.x] = shared_data[tid];
    }
}

// ============================================================================
// 2단계 셰이더: 블록 합계의 Prefix Sum
// ============================================================================
//
// block_sums 배열에 대해 Prefix Sum을 수행합니다.
// 워크그룹 수가 256개 이하라고 가정합니다.
//
@compute @workgroup_size(256, 1, 1)
fn prefix_sum_blocks(
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let tid = local_id.x;
    let num_blocks = arrayLength(&block_sums);

    // 데이터 로드
    if tid < num_blocks {
        shared_data[tid] = block_sums[tid];
    } else {
        shared_data[tid] = 0.0;
    }
    workgroupBarrier();

    // Hillis-Steele Prefix Sum
    for (var offset: u32 = 1u; offset < WORKGROUP_SIZE; offset *= 2u) {
        var add_value: f32 = 0.0;
        if tid >= offset {
            add_value = shared_data[tid - offset];
        }
        workgroupBarrier();
        shared_data[tid] = shared_data[tid] + add_value;
        workgroupBarrier();
    }

    // 결과 저장
    if tid < num_blocks {
        block_sums[tid] = shared_data[tid];
    }
}

// ============================================================================
// 3단계 셰이더: 최종 결과 계산
// ============================================================================
//
// 각 워크그룹의 결과에 이전 워크그룹들의 합계를 더합니다.
//
// 예시 (워크그룹 크기 4, 데이터 8개):
// - 워크그룹 0 결과: [1, 3, 6, 10]
// - 워크그룹 1 결과: [5, 11, 18, 26]
// - block_sums 원본: [10, 26]
// - block_sums prefix sum: [10, 36]
//
// 최종 결과:
// - 워크그룹 0: [1, 3, 6, 10] (변경 없음)
// - 워크그룹 1: [5+10, 11+10, 18+10, 26+10] = [15, 21, 28, 36]
//
@compute @workgroup_size(256, 1, 1)
fn add_block_sums(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>
) {
    let gid = global_id.x;
    let data_len = arrayLength(&output_data);

    // 첫 번째 워크그룹은 이미 올바른 값을 가지고 있음
    if workgroup_id.x == 0u {
        return;
    }

    if gid < data_len {
        // 이전 워크그룹의 prefix sum 결과를 더함
        // block_sums[i]는 워크그룹 0~i까지의 합계
        // 따라서 워크그룹 i의 원소들에는 block_sums[i-1]을 더해야 함
        output_data[gid] = output_data[gid] + block_sums[workgroup_id.x - 1u];
    }
}
