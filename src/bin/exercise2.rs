//! # Exercise 2: 병렬 리덕션 (Parallel Reduction)
//!
//! 이 예제는 GPU에서 대규모 배열의 합계를 병렬로 계산하는 방법을 보여줍니다.
//!
//! ## 학습 목표
//! - `var<workgroup>` 공유 메모리 사용법
//! - `workgroupBarrier()` 동기화 이해
//! - 트리 기반 병렬 리덕션 알고리즘
//! - `@builtin(local_invocation_id)` vs `@builtin(global_invocation_id)`
//! - 다중 패스 알고리즘 (부분합 → 최종합)
//!
//! ## 병렬 리덕션이란?
//!
//! 리덕션(Reduction)은 배열의 모든 원소를 하나의 값으로 "축소"하는 연산입니다.
//! - 합계: [1, 2, 3, 4] → 10
//! - 최대값: [1, 5, 3, 2] → 5
//! - 곱: [2, 3, 4] → 24
//!
//! CPU에서 순차적으로 하면 O(n) 시간이 걸리지만,
//! GPU에서 병렬로 하면 O(log n) 시간에 가능합니다!
//!
//! ## 실행 방법
//! ```bash
//! cargo run --bin exercise2
//! ```

use learn_wgpu_compute_shader::{calculate_workgroup_count, read_buffer_sync, GpuContext};
use wgpu::util::DeviceExt;

// 워크그룹 크기 - 셰이더의 @workgroup_size와 일치해야 함!
const WORKGROUP_SIZE: u32 = 256;

fn main() {
    // 로깅 초기화
    env_logger::init();
    println!("===========================================");
    println!("Exercise 2: 병렬 리덕션 (Parallel Reduction)");
    println!("===========================================\n");

    // ========================================================================
    // 1단계: GPU 초기화 및 데이터 준비
    // ========================================================================
    println!("[1단계] GPU 초기화 및 데이터 준비...");
    let ctx = pollster::block_on(GpuContext::new());
    println!("  GPU: {}", ctx.adapter.get_info().name);

    // 테스트 데이터: 1부터 65536까지의 합
    // 공식: n * (n + 1) / 2 = 65536 * 65537 / 2 = 2,147,516,416
    let data_size: u32 = 65536;
    let input_data: Vec<f32> = (1..=data_size).map(|x| x as f32).collect();

    // CPU에서 기대값 계산 (검증용)
    let expected_sum: f32 = input_data.iter().sum();
    println!("  데이터 크기: {} 개", data_size);
    println!("  기대 합계: {}", expected_sum);

    // 워크그룹 수 계산
    let workgroup_count = calculate_workgroup_count(data_size, WORKGROUP_SIZE);
    println!("  워크그룹 수: {} (각 {}개 스레드)\n", workgroup_count, WORKGROUP_SIZE);

    // ========================================================================
    // 2단계: GPU 버퍼 생성
    // ========================================================================
    println!("[2단계] GPU 버퍼 생성...");

    // 입력 버퍼 (읽기 전용)
    let input_buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Input Buffer"),
            contents: bytemuck::cast_slice(&input_data),
            usage: wgpu::BufferUsages::STORAGE,
        });

    // 부분합 버퍼 (각 워크그룹의 결과를 저장)
    // 워크그룹 수만큼의 f32 공간 필요
    let partial_sum_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Partial Sum Buffer"),
        size: (workgroup_count as usize * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    // 스테이징 버퍼 (결과 읽기용)
    let staging_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Staging Buffer"),
        size: (workgroup_count as usize * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    println!("  ✓ 버퍼 생성 완료\n");

    // ========================================================================
    // 3단계: 셰이더 및 파이프라인 생성
    // ========================================================================
    println!("[3단계] 파이프라인 생성...");
    let shader_source = include_str!("../shaders/exercise2.wgsl");
    let shader_module = ctx.create_shader_module("Exercise 2 Shader", shader_source);

    // Bind Group Layout
    let bind_group_layout =
        ctx.device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Reduce Bind Group Layout"),
                entries: &[
                    // @binding(0): 입력 버퍼 (읽기 전용)
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // @binding(1): 부분합 버퍼 (읽기/쓰기)
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

    let pipeline_layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Reduce Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            immediate_size: 0,
        });

    // 1단계 파이프라인: reduce_sum
    let reduce_sum_pipeline =
        ctx.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Reduce Sum Pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader_module,
                entry_point: Some("reduce_sum"), // 첫 번째 셰이더 함수
                compilation_options: Default::default(),
                cache: None,
            });

    // 2단계 파이프라인: reduce_final (부분합들을 최종 합산)
    // 단일 워크그룹용 레이아웃
    let final_bind_group_layout =
        ctx.device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Final Reduce Bind Group Layout"),
                entries: &[
                    // partial_sums만 필요 (입력과 출력 겸용)
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

    let final_pipeline_layout =
        ctx.device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Final Reduce Pipeline Layout"),
                bind_group_layouts: &[&final_bind_group_layout],
                immediate_size: 0,
            });

    let reduce_final_pipeline =
        ctx.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Reduce Final Pipeline"),
                layout: Some(&final_pipeline_layout),
                module: &shader_module,
                entry_point: Some("reduce_final"),
                compilation_options: Default::default(),
                cache: None,
            });

    println!("  ✓ 파이프라인 생성 완료\n");

    // ========================================================================
    // 4단계: Bind Group 생성
    // ========================================================================
    println!("[4단계] Bind Group 생성...");
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Reduce Bind Group"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: partial_sum_buffer.as_entire_binding(),
            },
        ],
    });

    let final_bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Final Reduce Bind Group"),
        layout: &final_bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 1,
            resource: partial_sum_buffer.as_entire_binding(),
        }],
    });
    println!("  ✓ Bind Group 생성 완료\n");

    // ========================================================================
    // 5단계: GPU 명령 실행
    // ========================================================================
    println!("[5단계] GPU 리덕션 실행...");
    println!("  패스 1: 원본 데이터 → 부분합 ({} → {} 워크그룹)", data_size, workgroup_count);

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Reduce Encoder"),
        });

    // 패스 1: 원본 데이터 → 부분합
    {
        let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Reduce Sum Pass"),
            timestamp_writes: None,
        });
        compute_pass.set_pipeline(&reduce_sum_pipeline);
        compute_pass.set_bind_group(0, &bind_group, &[]);
        compute_pass.dispatch_workgroups(workgroup_count, 1, 1);
    }

    // 패스 2: 부분합 → 최종 결과
    // 부분합이 256개 이하면 단일 워크그룹으로 처리 가능
    if workgroup_count <= WORKGROUP_SIZE {
        println!("  패스 2: 부분합 → 최종 결과 (단일 워크그룹)");
        let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Reduce Final Pass"),
            timestamp_writes: None,
        });
        compute_pass.set_pipeline(&reduce_final_pipeline);
        compute_pass.set_bind_group(0, &final_bind_group, &[]);
        compute_pass.dispatch_workgroups(1, 1, 1);
    } else {
        println!("  ⚠ 부분합이 {}개로 256개 초과, 추가 패스 필요", workgroup_count);
        // 실제로는 재귀적으로 리덕션을 수행해야 하지만,
        // 이 예제에서는 간단히 CPU에서 마무리합니다.
    }

    ctx.queue.submit(Some(encoder.finish()));
    println!("  ✓ GPU 명령 제출 완료\n");

    // ========================================================================
    // 6단계: 결과 읽기 및 검증
    // ========================================================================
    println!("[6단계] 결과 읽기 및 검증...");

    // 결과는 partial_sum_buffer[0]에 저장됨
    let partial_sums: Vec<f32> = read_buffer_sync(
        &ctx,
        &partial_sum_buffer,
        &staging_buffer,
        (workgroup_count as usize * std::mem::size_of::<f32>()) as u64,
    );

    // GPU 결과
    let gpu_sum = partial_sums[0];

    // 비교
    let diff = (gpu_sum - expected_sum).abs();
    let relative_error = diff / expected_sum * 100.0;

    println!("\n  결과 비교:");
    println!("  ─────────────────────────────────────");
    println!("  CPU 합계 (기대값): {:.1}", expected_sum);
    println!("  GPU 합계 (결과):   {:.1}", gpu_sum);
    println!("  차이:              {:.6}", diff);
    println!("  상대 오차:         {:.6}%", relative_error);
    println!("  ─────────────────────────────────────");

    // 부동소수점 오차 허용 (큰 수의 합이라 약간의 오차 발생 가능)
    if relative_error < 0.001 {
        println!("\n  ✓ 결과가 올바릅니다! 병렬 리덕션 성공!");
    } else {
        println!("\n  ✗ 오차가 큽니다. 알고리즘을 확인하세요.");
    }

    // 부분합 확인 (처음 몇 개)
    println!("\n  처음 5개 워크그룹의 부분합:");
    for (i, sum) in partial_sums.iter().take(5).enumerate() {
        // 각 워크그룹은 256개의 연속된 숫자를 담당
        let start = i as u32 * WORKGROUP_SIZE + 1;
        let end = std::cmp::min(start + WORKGROUP_SIZE - 1, data_size);
        let expected: f32 = (start..=end).map(|x| x as f32).sum();
        println!("    워크그룹 {}: {:.1} (기대값: {:.1})", i, sum, expected);
    }

    println!("\n===========================================");
    println!("병렬 리덕션 완료!");
    println!("===========================================");
}
