//! # Exercise 1: Hello Compute - 기초 Compute Shader
//!
//! 이 예제는 GPU Compute Shader의 가장 기본적인 사용법을 보여줍니다.
//!
//! ## 학습 목표
//! - wgpu 디바이스와 큐 초기화
//! - Storage Buffer 생성 및 사용
//! - WGSL Compute Shader 작성
//! - Compute Pipeline 생성
//! - Bind Group 설정
//! - dispatch_workgroups로 GPU 작업 실행
//! - 결과를 CPU로 읽어오기
//!
//! ## 실행 방법
//! ```bash
//! cargo run --bin exercise1
//! ```

use learn_wgpu_compute_shader::{calculate_workgroup_count, read_buffer_sync, GpuContext};

// 워크그룹 크기 - 셰이더의 @workgroup_size와 일치해야 함!
const WORKGROUP_SIZE: u32 = 64;

fn main() {
    // ========================================================================
    // 0단계: 로깅 초기화
    // ========================================================================
    // env_logger를 사용하여 wgpu의 내부 로그를 확인할 수 있습니다.
    // RUST_LOG=info cargo run --bin exercise1 로 실행하면 더 자세한 로그 출력
    env_logger::init();
    println!("===========================================");
    println!("Exercise 1: Hello Compute - 기초 Compute Shader");
    println!("===========================================\n");

    // ========================================================================
    // 1단계: GPU 컨텍스트 초기화
    // ========================================================================
    // pollster::block_on은 async 함수를 동기적으로 실행합니다.
    // GpuContext::new()는 Instance, Adapter, Device, Queue를 생성합니다.
    println!("[1단계] GPU 초기화 중...");
    let ctx = pollster::block_on(GpuContext::new());
    println!("  ✓ GPU 초기화 완료: {}\n", ctx.adapter.get_info().name);

    // ========================================================================
    // 2단계: 입력 데이터 준비
    // ========================================================================
    // 1.0부터 100.0까지의 f32 배열을 생성합니다.
    // 이 데이터가 GPU로 전송되어 처리됩니다.
    println!("[2단계] 입력 데이터 준비...");
    let input_data: Vec<f32> = (1..=100).map(|x| x as f32).collect();
    println!("  입력 데이터: {} 개의 숫자 (1.0 ~ 100.0)", input_data.len());
    println!("  처음 5개: {:?}", &input_data[..5]);
    println!("  마지막 5개: {:?}\n", &input_data[95..]);

    // ========================================================================
    // 3단계: GPU 버퍼 생성
    // ========================================================================
    // GPU에서 데이터를 처리하려면 버퍼가 필요합니다.
    //
    // Storage Buffer: GPU에서 읽고 쓸 수 있는 버퍼
    // - 입력 데이터를 담아 GPU로 전송
    // - Compute Shader가 이 버퍼의 데이터를 수정
    //
    // Staging Buffer: 결과를 CPU로 읽어오기 위한 버퍼
    // - GPU 메모리는 직접 CPU에서 접근 불가
    // - 결과를 Staging Buffer로 복사 후 CPU에서 읽음
    println!("[3단계] GPU 버퍼 생성...");
    let buffer_size = (input_data.len() * std::mem::size_of::<f32>()) as u64;
    println!("  버퍼 크기: {} bytes", buffer_size);

    // Storage Buffer 생성 (입력/출력 겸용)
    // read_only = false: 셰이더에서 읽기/쓰기 모두 가능
    let storage_buffer = ctx.create_storage_buffer("Storage Buffer", &input_data, false);
    println!("  ✓ Storage Buffer 생성 완료");

    // Staging Buffer 생성 (결과 읽기용)
    let staging_buffer = ctx.create_staging_buffer("Staging Buffer", buffer_size);
    println!("  ✓ Staging Buffer 생성 완료\n");

    // ========================================================================
    // 4단계: Compute Shader 로드
    // ========================================================================
    // WGSL 셰이더 소스를 컴파일하여 ShaderModule을 생성합니다.
    // include_str! 매크로는 컴파일 시점에 파일 내용을 문자열로 포함합니다.
    println!("[4단계] Compute Shader 로드...");
    let shader_source = include_str!("../shaders/exercise1.wgsl");
    let shader_module = ctx.create_shader_module("Exercise 1 Shader", shader_source);
    println!("  ✓ 셰이더 컴파일 완료\n");

    // ========================================================================
    // 5단계: Bind Group Layout 생성
    // ========================================================================
    // Bind Group Layout은 셰이더가 사용할 리소스의 "구조"를 정의합니다.
    // 셰이더에서 @group(0) @binding(0)으로 선언한 리소스의 타입을 명시합니다.
    //
    // 왜 필요한가?
    // - GPU 파이프라인을 생성할 때 리소스 구조를 알아야 함
    // - 런타임에 실제 버퍼를 바인딩할 때 이 레이아웃과 일치해야 함
    println!("[5단계] Bind Group Layout 생성...");
    let bind_group_layout =
        ctx.device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Compute Bind Group Layout"),
                entries: &[
                    // @group(0) @binding(0)에 해당
                    wgpu::BindGroupLayoutEntry {
                        binding: 0, // @binding(0)
                        // 컴퓨트 셰이더에서만 사용 가능
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            // 스토리지 버퍼, 읽기/쓰기 가능
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            // 동적 오프셋 사용 안 함
                            has_dynamic_offset: false,
                            // 최소 바인딩 크기 (None = 자동)
                            min_binding_size: None,
                        },
                        // 배열이 아닌 단일 바인딩
                        count: None,
                    },
                ],
            });
    println!("  ✓ Bind Group Layout 생성 완료\n");

    // ========================================================================
    // 6단계: Compute Pipeline 생성
    // ========================================================================
    // Pipeline은 GPU가 실행할 프로그램의 전체 구성입니다.
    // - 사용할 셰이더
    // - 셰이더의 진입점 (entry_point)
    // - 리소스 레이아웃
    println!("[6단계] Compute Pipeline 생성...");
    let pipeline_layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Compute Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            immediate_size: 0,
            
        });

    let compute_pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Exercise 1 Compute Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader_module,
            entry_point: Some("main"), // 셰이더의 fn main() 함수
            compilation_options: Default::default(),
            cache: None,
        });
    println!("  ✓ Compute Pipeline 생성 완료\n");

    // ========================================================================
    // 7단계: Bind Group 생성
    // ========================================================================
    // Bind Group은 실제 GPU 리소스(버퍼, 텍스처 등)를 Bind Group Layout에 연결합니다.
    // Layout이 "구조"라면, Bind Group은 "실제 데이터"입니다.
    println!("[7단계] Bind Group 생성...");
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Compute Bind Group"),
        layout: &bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: storage_buffer.as_entire_binding(),
        }],
    });
    println!("  ✓ Bind Group 생성 완료\n");

    // ========================================================================
    // 8단계: Command 인코딩 및 실행
    // ========================================================================
    // GPU 명령은 CommandEncoder를 통해 기록됩니다.
    // 모든 명령을 기록한 후 queue.submit()으로 GPU에 제출합니다.
    println!("[8단계] GPU 명령 실행...");

    // 워크그룹 수 계산
    // 데이터 100개, 워크그룹 크기 64 → 2개의 워크그룹 필요
    let workgroup_count = calculate_workgroup_count(input_data.len() as u32, WORKGROUP_SIZE);
    println!("  데이터 크기: {}", input_data.len());
    println!("  워크그룹 크기: {}", WORKGROUP_SIZE);
    println!("  워크그룹 수: {}", workgroup_count);

    // CommandEncoder 생성
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Compute Encoder"),
        });

    // Compute Pass 시작
    // GPU에서 컴퓨트 작업을 수행하는 구간을 정의합니다.
    {
        let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Exercise 1 Compute Pass"),
            timestamp_writes: None,
        });

        // 파이프라인 설정
        compute_pass.set_pipeline(&compute_pipeline);

        // Bind Group 설정 (그룹 0)
        compute_pass.set_bind_group(0, &bind_group, &[]);

        // 워크그룹 디스패치 (GPU 작업 실행!)
        // dispatch_workgroups(x, y, z): x×y×z개의 워크그룹을 실행
        // 각 워크그룹은 64개의 스레드를 가짐 (셰이더에서 정의)
        compute_pass.dispatch_workgroups(workgroup_count, 1, 1);
    }

    // 명령 제출
    ctx.queue.submit(Some(encoder.finish()));
    println!("  ✓ GPU 명령 제출 완료\n");

    // ========================================================================
    // 9단계: 결과 읽기
    // ========================================================================
    // GPU 메모리에서 결과를 CPU로 읽어옵니다.
    // 이 과정은 비동기적이지만, poll(Wait)로 완료를 기다립니다.
    println!("[9단계] 결과 읽기...");
    let result: Vec<f32> = read_buffer_sync(&ctx, &storage_buffer, &staging_buffer, buffer_size);
    println!("  ✓ 결과 읽기 완료\n");

    // ========================================================================
    // 10단계: 결과 검증
    // ========================================================================
    // GPU 계산 결과가 올바른지 확인합니다.
    println!("[10단계] 결과 검증...");
    println!("  처음 10개 결과:");
    for i in 0..10 {
        let input = input_data[i];
        let output = result[i];
        let expected = input * input;
        let status = if (output - expected).abs() < 0.001 {
            "✓"
        } else {
            "✗"
        };
        println!("    {} -> {} (기대값: {}) {}", input, output, expected, status);
    }

    // 전체 검증
    let mut all_correct = true;
    for i in 0..input_data.len() {
        let expected = input_data[i] * input_data[i];
        if (result[i] - expected).abs() >= 0.001 {
            all_correct = false;
            println!("  ✗ 오류 at index {}: {} != {}", i, result[i], expected);
        }
    }

    println!();
    if all_correct {
        println!("===========================================");
        println!("✓ 모든 결과가 올바릅니다! GPU 계산 성공!");
        println!("===========================================");
    } else {
        println!("✗ 일부 결과가 올바르지 않습니다.");
    }

    println!("\n마지막 5개 결과:");
    for i in 95..100 {
        println!("  {} -> {} ({}^2)", input_data[i], result[i], input_data[i] as u32);
    }
}
