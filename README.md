# wgpu Compute Shader 학습 프로젝트

GPU 병렬 컴퓨팅의 기초부터 심화까지 단계별로 학습할 수 있는 예제 모음입니다.

## 개요

### Compute Shader란?

Compute Shader는 그래픽 렌더링이 아닌 **범용 병렬 연산**을 위한 GPU 프로그램입니다.

```
CPU (순차 처리)          GPU (병렬 처리)
┌─────────────────┐      ┌─────────────────────────────┐
│ 코어 1개~16개    │      │ 코어 수천 개                  │
│ for i in 0..N   │      │ 모든 i를 "동시에" 처리         │
│   process(i)    │      │ process(0), process(1), ...  │
└─────────────────┘      └─────────────────────────────┘
```

**GPU가 빠른 이유**: 수천 개의 코어가 동일한 작업을 동시에 수행!

### wgpu란?

[wgpu](https://wgpu.rs/)는 Rust로 작성된 크로스 플랫폼 그래픽/컴퓨트 라이브러리입니다.

- **Vulkan**, **Metal**, **DirectX 12**, **WebGPU** 등 다양한 백엔드 지원
- 안전하고 이식성 있는 GPU 프로그래밍
- WebAssembly로 컴파일하여 브라우저에서도 실행 가능

---

## 시스템 요구사항

- **Rust**: 1.70 이상
- **운영체제**: macOS, Windows, Linux
- **GPU**: Vulkan, Metal, 또는 DirectX 12 지원 GPU

---

## 설치 및 빌드

```bash
# 저장소 클론
git clone <repository-url>
cd learn-wgpu-compute-shader

# 의존성 설치 및 빌드
cargo build --release

# 특정 예제 실행
cargo run --bin exercise1
```

---

## 예제 목록

| Exercise | 주제 | 난이도 | 핵심 개념 |
|----------|------|--------|-----------|
| 1 | Hello Compute | ⭐ 기초 | 기본 파이프라인, 버퍼, 디스패치 |
| 2 | 병렬 리덕션 | ⭐⭐ 중급 | 공유 메모리, 배리어, 동기화 |
| 3 | 이미지 프로세싱 | ⭐⭐ 중급 | 텍스처, 2D 워크그룹 |
| 4 | Prefix Sum | ⭐⭐⭐ 고급 | 멀티패스 알고리즘 |
| 5 | Game of Life | ⭐⭐⭐ 고급 | Ping-Pong 버퍼, 실시간 시각화 |

---

## Exercise 1: Hello Compute (기초)

### 실행 방법
```bash
cargo run --bin exercise1
```

### 학습 목표
- wgpu 디바이스/큐 초기화 방법
- Storage Buffer 생성 및 사용
- WGSL 셰이더 기초 문법
- Compute Pipeline 생성
- Bind Group 설정
- `dispatch_workgroups()`로 GPU 작업 실행
- 결과를 CPU로 읽어오기

### 핵심 개념: 워크그룹 (Workgroup)

GPU에서 작업은 **워크그룹** 단위로 실행됩니다.

```
데이터: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, ...]

워크그룹 0          워크그룹 1          워크그룹 2
├─스레드 0~63─┤    ├─스레드 64~127─┤   ├─스레드 128~191─┤
│ data[0~63]  │    │ data[64~127] │   │ data[128~191] │
```

**워크그룹 크기**: 셰이더에서 `@workgroup_size(64)`로 정의
**워크그룹 수**: CPU에서 `dispatch_workgroups(n, 1, 1)`으로 지정

### 코드 흐름

```
1. GPU 초기화 (Instance → Adapter → Device/Queue)
           ↓
2. 버퍼 생성 (Storage Buffer, Staging Buffer)
           ↓
3. 셰이더 로드 (WGSL 소스 → ShaderModule)
           ↓
4. 파이프라인 생성 (Pipeline Layout → Compute Pipeline)
           ↓
5. Bind Group 생성 (버퍼를 셰이더에 연결)
           ↓
6. 명령 인코딩 (Compute Pass → dispatch_workgroups)
           ↓
7. 결과 읽기 (copy_buffer → map_async → CPU 읽기)
```

### WGSL 셰이더 설명

```wgsl
// 바인딩 선언: CPU에서 연결할 버퍼
@group(0) @binding(0)
var<storage, read_write> data: array<f32>;

// 컴퓨트 셰이더 진입점
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;  // 현재 스레드의 ID

    // 범위 체크 (중요!)
    if index >= arrayLength(&data) {
        return;
    }

    // 연산 수행
    data[index] = data[index] * data[index];
}
```

### 예상 출력

```
[1단계] GPU 초기화 완료: Apple M1 Pro
[2단계] 입력 데이터: 100개 (1.0 ~ 100.0)
...
[10단계] 결과 검증...
  1.0 -> 1.0 ✓
  2.0 -> 4.0 ✓
  3.0 -> 9.0 ✓
  ...
✓ 모든 결과가 올바릅니다!
```

---

## Exercise 2: 병렬 리덕션 (중급)

### 실행 방법
```bash
cargo run --bin exercise2
```

### 학습 목표
- `var<workgroup>` 공유 메모리 사용법
- `workgroupBarrier()` 동기화
- 트리 기반 병렬 리덕션 알고리즘
- `@builtin(local_invocation_id)` vs `@builtin(global_invocation_id)`

### 핵심 개념: 병렬 리덕션

**리덕션**: 배열의 모든 원소를 하나의 값으로 축소 (합계, 최대값 등)

```
순차 리덕션: O(n) 시간
sum = 0
for i in 0..n:
    sum += data[i]

병렬 리덕션: O(log n) 시간
[1, 2, 3, 4, 5, 6, 7, 8]
     ↓ 1단계: 이웃끼리 더함
[3, -, 7, -, 11, -, 15, -]
     ↓ 2단계
[10, -, -, -, 26, -, -, -]
     ↓ 3단계
[36, -, -, -, -, -, -, -]  ← 결과!
```

### 핵심 개념: 공유 메모리

```wgsl
// 워크그룹 내 모든 스레드가 공유하는 메모리
var<workgroup> shared_data: array<f32, 256>;

// 중요: 다른 스레드가 쓴 값을 읽으려면 barrier 필요!
shared_data[tid] = input_data[gid];
workgroupBarrier();  // 모든 스레드가 여기까지 올 때까지 대기
// 이제 안전하게 다른 스레드의 값을 읽을 수 있음
```

### 예상 출력

```
  CPU 합계 (기대값): 2147516416.0
  GPU 합계 (결과):   2147516416.0
  ✓ 결과가 올바릅니다!
```

---

## Exercise 3: 이미지 프로세싱 (중급)

### 실행 방법
```bash
cargo run --bin exercise3
```

### 학습 목표
- 2D 워크그룹 `@workgroup_size(16, 16)` 사용법
- 텍스처와 스토리지 텍스처 차이
- `textureLoad()`와 `textureStore()` 사용법
- 이미지 필터 구현

### 핵심 개념: 2D 워크그룹

이미지 처리에서는 2D 워크그룹이 효율적입니다:

```
이미지 512x512
┌─────────────────────────────────────┐
│ 워크그룹 (0,0)  워크그룹 (1,0) ...  │
│   16x16 픽셀     16x16 픽셀         │
│ 워크그룹 (0,1)  워크그룹 (1,1) ...  │
│   ...           ...                 │
└─────────────────────────────────────┘

dispatch_workgroups(32, 32, 1)  // 32×32 = 1024 워크그룹
각 워크그룹 16×16 = 256 스레드
총 262,144 스레드 = 512×512 픽셀
```

### 그레이스케일 변환 공식

```wgsl
// ITU-R BT.601 표준 가중치
// 인간의 눈이 초록에 가장 민감하므로 가중치가 높음
let luminance = 0.299 * R + 0.587 * G + 0.114 * B;
```

### 생성되는 파일

- `output_original.png` - 원본 테스트 이미지
- `output_grayscale.png` - 그레이스케일 변환
- `output_invert.png` - 색상 반전
- `output_sepia.png` - 세피아 필터

---

## Exercise 4: Prefix Sum (고급)

### 실행 방법
```bash
cargo run --bin exercise4
```

### 학습 목표
- Hillis-Steele 병렬 Prefix Sum 알고리즘
- 멀티패스 알고리즘 구현
- 워크그룹 간 동기화 패턴

### 핵심 개념: Prefix Sum (Scan)

```
입력:  [1, 2, 3,  4,  5,  6,  7,  8]
출력:  [1, 3, 6, 10, 15, 21, 28, 36]  (누적합)
```

### 왜 중요한가?

Prefix Sum은 많은 병렬 알고리즘의 **기초**입니다:
- **병렬 정렬** (Radix Sort): 각 원소의 위치 계산
- **스트림 압축**: 조건을 만족하는 원소만 추출
- **히스토그램**: 빈도수 누적

### 3-패스 알고리즘

```
데이터: [1,1,1,1 | 1,1,1,1 | 1,1,1,1 | 1,1,1,1]
         블록0      블록1      블록2      블록3

패스 1: 블록 내 Prefix Sum
       [1,2,3,4 | 1,2,3,4 | 1,2,3,4 | 1,2,3,4]
       블록합: [4, 4, 4, 4]

패스 2: 블록합의 Prefix Sum
       블록합: [4, 8, 12, 16]

패스 3: 이전 블록합을 각 블록에 더함
       [1,2,3,4 | 5,6,7,8 | 9,10,11,12 | 13,14,15,16]
```

---

## Exercise 5: Game of Life (고급)

### 실행 방법
```bash
cargo run --bin exercise5
```

### 조작법
- **Space**: 일시정지/재개
- **R**: 랜덤 재시작
- **ESC**: 종료

### 학습 목표
- Ping-Pong 버퍼링 (더블 버퍼링) 패턴
- Compute Shader와 Render Pipeline 통합
- winit 이벤트 루프와 wgpu 연동
- 실시간 시뮬레이션 구현

### Game of Life 규칙

| 현재 상태 | 이웃 수 | 다음 상태 |
|-----------|---------|-----------|
| 살아있음 | 2-3 | 생존 |
| 살아있음 | <2 또는 >3 | 사망 |
| 죽어있음 | 3 | 탄생 |
| 죽어있음 | ≠3 | 죽음 유지 |

### 핵심 개념: Ping-Pong 버퍼링

```
프레임 0: 버퍼 A 읽기 → 버퍼 B 쓰기
프레임 1: 버퍼 B 읽기 → 버퍼 A 쓰기
프레임 2: 버퍼 A 읽기 → 버퍼 B 쓰기
...

왜 필요한가?
- 같은 버퍼를 읽고 쓰면 다른 스레드가 이미 업데이트된 값을 읽을 수 있음
- 모든 셀이 "동시에" 업데이트되어야 하므로 분리된 버퍼 필요
```

### 렌더링 파이프라인

```
1. Compute Shader: 셀 상태 업데이트 (update)
        ↓
2. Compute Shader: 상태를 텍스처로 변환 (render)
        ↓
3. Render Pipeline: 텍스처를 화면에 표시 (blit)
```

---

## WGSL 문법 요약

### 기본 타입

```wgsl
// 스칼라
var x: f32 = 1.0;      // 32비트 부동소수점
var i: u32 = 42u;      // 32비트 부호 없는 정수
var s: i32 = -1;       // 32비트 부호 있는 정수
var b: bool = true;    // 불린

// 벡터
var v2: vec2<f32> = vec2<f32>(1.0, 2.0);
var v3: vec3<u32> = vec3<u32>(1u, 2u, 3u);
var v4: vec4<f32> = vec4<f32>(1.0, 2.0, 3.0, 4.0);

// 행렬
var m: mat4x4<f32> = mat4x4<f32>(...);

// 배열
var arr: array<f32, 10>;           // 고정 크기
var<storage> data: array<f32>;     // 동적 크기 (storage만)
```

### 내장 함수

```wgsl
// 수학
let a = abs(x);
let b = min(x, y);
let c = max(x, y);
let d = clamp(x, min_val, max_val);
let e = sqrt(x);
let f = sin(x);

// 배열
let len = arrayLength(&data);

// 텍스처
let pixel = textureLoad(tex, coords, mip_level);
textureStore(tex, coords, value);
let size = textureDimensions(tex);

// 동기화
workgroupBarrier();
storageBarrier();
```

### 내장 변수 (Builtins)

```wgsl
@builtin(global_invocation_id) global_id: vec3<u32>
// 전체 디스패치에서의 스레드 위치

@builtin(local_invocation_id) local_id: vec3<u32>
// 워크그룹 내에서의 스레드 위치

@builtin(workgroup_id) workgroup_id: vec3<u32>
// 워크그룹 번호

@builtin(num_workgroups) num_workgroups: vec3<u32>
// 총 워크그룹 수
```

---

## 추가 학습 자료

- [Learn Wgpu Tutorial](https://sotrh.github.io/learn-wgpu/)
- [WebGPU Fundamentals](https://webgpufundamentals.org/)
- [wgpu Rust 문서](https://docs.rs/wgpu/)
- [WGSL Specification](https://www.w3.org/TR/WGSL/)
- [GPU Gems 3 - Parallel Prefix Sum](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda)

---

## 문제 해결

### GPU를 찾을 수 없음

```
GPU 어댑터를 찾을 수 없습니다
```

해결: 그래픽 드라이버를 최신 버전으로 업데이트하세요.

### 컴파일 오류

```
error: cannot find type `wgpu` in this scope
```

해결: `Cargo.toml`에 wgpu 의존성이 있는지 확인하세요.

### 셰이더 컴파일 오류

WGSL 문법 오류가 있으면 런타임에 패닉이 발생합니다.
셰이더 파일의 문법을 확인하세요.

---

## 라이선스

MIT License
