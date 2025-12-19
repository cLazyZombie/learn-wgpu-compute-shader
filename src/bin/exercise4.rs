//! # Exercise 4: Prefix Sum (Scan) - 병렬 누적합
//!
//! 이 예제는 GPU에서 Prefix Sum (누적합)을 계산하는 방법을 보여줍니다.
//!
//! ## Prefix Sum이란?
//!
//! 입력:  [1, 2, 3, 4,  5]
//! 출력:  [1, 3, 6, 10, 15]  (각 위치까지의 누적합)
//!
//! ## 학습 목표
//! - Hillis-Steele 병렬 Prefix Sum 알고리즘
//! - 다중 패스 알고리즘 구현
//! - 블록 간 동기화 패턴
//! - 복잡한 병렬 알고리즘 설계
//!
//! ## 왜 중요한가?
//!
//! Prefix Sum은 많은 병렬 알고리즘의 기초입니다:
//! - **병렬 정렬**: Radix Sort에서 위치 계산
//! - **스트림 압축**: 조건을 만족하는 원소만 추출
//! - **히스토그램**: 빈도수 누적
//! - **그래프 알고리즘**: BFS, 연결 요소 등
//!
//! ## 실행 방법
//! ```bash
//! cargo run --bin exercise4
//! ```

use learn_wgpu_compute_shader::{calculate_workgroup_count, read_buffer_sync, GpuContext};
use wgpu::util::DeviceExt;

const WORKGROUP_SIZE: u32 = 256;

fn main() {
    env_logger::init();
    println!("===========================================");
    println!("Exercise 4: Prefix Sum (Scan) - 병렬 누적합");
    println!("===========================================\n");

    // ========================================================================
    // 1단계: GPU 초기화 및 데이터 준비
    // ========================================================================
    println!("[1단계] GPU 초기화 및 데이터 준비...");
    let ctx = pollster::block_on(GpuContext::new());
    println!("  GPU: {}", ctx.adapter.get_info().name);

    // 테스트 데이터: 모두 1인 배열 (검증하기 쉬움)
    // 결과: [1, 2, 3, 4, 5, ...]
    let data_size: u32 = 4096; // 16 워크그룹
    let input_data: Vec<f32> = vec![1.0; data_size as usize];

    println!("  데이터 크기: {} 개", data_size);
    println!("  입력: 모두 1.0");
    println!("  기대 출력: [1, 2, 3, 4, ...]\n");

    // 워크그룹 수 계산
    let workgroup_count = calculate_workgroup_count(data_size, WORKGROUP_SIZE);
    println!("  워크그룹 수: {}\n", workgroup_count);

    // ========================================================================
    // 2단계: GPU 버퍼 생성
    // ========================================================================
    println!("[2단계] GPU 버퍼 생성...");

    let buffer_size = (data_size as usize * std::mem::size_of::<f32>()) as u64;
    let block_sums_size = (workgroup_count as usize * std::mem::size_of::<f32>()) as u64;

    // 입력 버퍼
    let input_buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Input Buffer"),
            contents: bytemuck::cast_slice(&input_data),
            usage: wgpu::BufferUsages::STORAGE,
        });

    // 출력 버퍼
    let output_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Output Buffer"),
        size: buffer_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    // 블록 합계 버퍼 (워크그룹 간 연결용)
    let block_sums_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Block Sums Buffer"),
        size: block_sums_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    // 스테이징 버퍼
    let staging_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Staging Buffer"),
        size: buffer_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    println!("  ✓ 버퍼 생성 완료\n");

    // ========================================================================
    // 3단계: 파이프라인 생성
    // ========================================================================
    println!("[3단계] 파이프라인 생성...");
    let shader_source = include_str!("../shaders/exercise4.wgsl");
    let shader_module = ctx.create_shader_module("Exercise 4 Shader", shader_source);

    // Bind Group Layout - 3개의 버퍼
    let bind_group_layout =
        ctx.device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Prefix Sum Bind Group Layout"),
                entries: &[
                    // @binding(0): 입력 버퍼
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
                    // @binding(1): 출력 버퍼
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
                    // @binding(2): 블록 합계 버퍼
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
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
            label: Some("Prefix Sum Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            immediate_size: 0,
            
        });

    // 3개의 파이프라인 (3단계 알고리즘)
    let local_scan_pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Local Prefix Sum Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: Some("prefix_sum_local"),
            compilation_options: Default::default(),
            cache: None,
        });

    let block_scan_pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Block Prefix Sum Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: Some("prefix_sum_blocks"),
            compilation_options: Default::default(),
            cache: None,
        });

    let add_blocks_pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Add Block Sums Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: Some("add_block_sums"),
            compilation_options: Default::default(),
            cache: None,
        });

    println!("  ✓ 3개의 파이프라인 생성 완료\n");

    // Bind Group
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Prefix Sum Bind Group"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: block_sums_buffer.as_entire_binding(),
            },
        ],
    });

    // ========================================================================
    // 4단계: 3-패스 Prefix Sum 실행
    // ========================================================================
    println!("[4단계] Prefix Sum 실행 (3-패스 알고리즘)...");

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Prefix Sum Encoder"),
        });

    // 패스 1: 워크그룹 내 로컬 Prefix Sum
    println!("  패스 1: 워크그룹별 로컬 Prefix Sum");
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Local Prefix Sum Pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&local_scan_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(workgroup_count, 1, 1);
    }

    // 패스 2: 블록 합계들의 Prefix Sum
    println!("  패스 2: 블록 합계 Prefix Sum");
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Block Prefix Sum Pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&block_scan_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1); // 단일 워크그룹
    }

    // 패스 3: 최종 결과 계산
    println!("  패스 3: 블록 합계를 각 원소에 더함");
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Add Block Sums Pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&add_blocks_pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(workgroup_count, 1, 1);
    }

    ctx.queue.submit(Some(encoder.finish()));
    println!("  ✓ GPU 명령 제출 완료\n");

    // ========================================================================
    // 5단계: 결과 읽기 및 검증
    // ========================================================================
    println!("[5단계] 결과 읽기 및 검증...");

    let result: Vec<f32> = read_buffer_sync(&ctx, &output_buffer, &staging_buffer, buffer_size);

    // 검증: 모든 입력이 1이므로 결과는 [1, 2, 3, 4, ...]
    println!("\n  결과 샘플:");
    println!("  ─────────────────────────────────────");

    // 처음 10개
    println!("  처음 10개:");
    for i in 0..10 {
        let expected = (i + 1) as f32;
        let status = if (result[i] - expected).abs() < 0.001 { "✓" } else { "✗" };
        println!("    [{}] {} (기대: {}) {}", i, result[i], expected, status);
    }

    // 워크그룹 경계 확인 (256번째 원소)
    println!("\n  워크그룹 경계 (인덱스 255, 256):");
    println!("    [255] {} (기대: 256)", result[255]);
    println!("    [256] {} (기대: 257)", result[256]);

    // 마지막 10개
    println!("\n  마지막 10개:");
    for i in (data_size as usize - 10)..data_size as usize {
        let expected = (i + 1) as f32;
        let status = if (result[i] - expected).abs() < 0.001 { "✓" } else { "✗" };
        println!("    [{}] {} (기대: {}) {}", i, result[i], expected, status);
    }

    // 전체 검증
    let mut errors = 0;
    for i in 0..data_size as usize {
        let expected = (i + 1) as f32;
        if (result[i] - expected).abs() >= 0.001 {
            errors += 1;
            if errors <= 5 {
                println!("  ✗ 오류 at index {}: {} != {}", i, result[i], expected);
            }
        }
    }

    println!("\n  ─────────────────────────────────────");
    if errors == 0 {
        println!("  ✓ 모든 {} 개의 결과가 올바릅니다!", data_size);
    } else {
        println!("  ✗ {} 개의 오류 발견", errors);
    }

    println!("\n===========================================");
    println!("Prefix Sum 완료!");
    println!("===========================================");
}
