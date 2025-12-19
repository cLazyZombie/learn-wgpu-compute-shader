//! # Exercise 3: 이미지 프로세싱 - GPU 필터
//!
//! 이 예제는 GPU Compute Shader를 사용하여 이미지를 처리하는 방법을 보여줍니다.
//!
//! ## 학습 목표
//! - 2D 워크그룹 `@workgroup_size(16, 16)` 사용법
//! - 텍스처와 스토리지 텍스처 차이
//! - `textureLoad()`와 `textureStore()` 사용법
//! - 이미지 필터 구현 (그레이스케일, 반전, 세피아)
//!
//! ## 2D 워크그룹이란?
//!
//! 이미지 처리에서는 2D 워크그룹이 효율적입니다:
//! - 각 스레드가 하나의 픽셀을 담당
//! - 16×16 = 256개의 스레드가 16×16 픽셀 영역을 처리
//! - 공간적 지역성으로 캐시 효율 향상
//!
//! ## 실행 방법
//! ```bash
//! cargo run --bin exercise3
//! ```
//!
//! ## 출력 파일
//! - `output_grayscale.png`: 그레이스케일 결과
//! - `output_invert.png`: 색상 반전 결과
//! - `output_sepia.png`: 세피아 필터 결과

use image::{ImageBuffer, Rgba};
use learn_wgpu_compute_shader::GpuContext;

// 워크그룹 크기 (2D: 16×16 = 256 스레드)
const WORKGROUP_SIZE: u32 = 16;

fn main() {
    // 로깅 초기화
    env_logger::init();
    println!("===========================================");
    println!("Exercise 3: 이미지 프로세싱 - GPU 필터");
    println!("===========================================\n");

    // ========================================================================
    // 1단계: GPU 초기화
    // ========================================================================
    println!("[1단계] GPU 초기화...");
    let ctx = pollster::block_on(GpuContext::new());
    println!("  GPU: {}\n", ctx.adapter.get_info().name);

    // ========================================================================
    // 2단계: 테스트 이미지 생성
    // ========================================================================
    // 실제 이미지 파일이 없으므로 프로그래밍으로 생성
    println!("[2단계] 테스트 이미지 생성...");
    let width = 512u32;
    let height = 512u32;

    // 그라데이션 + 원 패턴의 테스트 이미지 생성
    let image_data = generate_test_image(width, height);
    println!("  이미지 크기: {}x{}", width, height);
    println!("  픽셀 수: {}", width * height);

    // 원본 이미지 저장
    save_image(&image_data, width, height, "output_original.png");
    println!("  ✓ 원본 이미지 저장: output_original.png\n");

    // ========================================================================
    // 3단계: GPU 텍스처 생성
    // ========================================================================
    println!("[3단계] GPU 텍스처 생성...");

    // 입력 텍스처 생성
    // - RGBA8 포맷 (채널당 8비트)
    // - COPY_DST: CPU에서 데이터 복사 가능
    // - TEXTURE_BINDING: 셰이더에서 읽기 가능
    let input_texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Input Texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm, // 0~1 정규화된 RGBA
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });

    // 출력 스토리지 텍스처 생성
    // - STORAGE_BINDING: 셰이더에서 쓰기 가능
    // - COPY_SRC: CPU로 데이터 복사 가능
    let output_texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Output Texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });

    // 텍스처 뷰 생성 (셰이더가 접근할 수 있는 형태)
    let input_view = input_texture.create_view(&wgpu::TextureViewDescriptor::default());
    let output_view = output_texture.create_view(&wgpu::TextureViewDescriptor::default());

    // 입력 텍스처에 이미지 데이터 복사
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &input_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &image_data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width), // RGBA = 4 bytes per pixel
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    println!("  ✓ 텍스처 생성 및 데이터 업로드 완료\n");

    // ========================================================================
    // 4단계: 셰이더 및 파이프라인 생성
    // ========================================================================
    println!("[4단계] 파이프라인 생성...");
    let shader_source = include_str!("../shaders/exercise3.wgsl");
    let shader_module = ctx.create_shader_module("Exercise 3 Shader", shader_source);

    // Bind Group Layout: 텍스처 바인딩 정의
    let bind_group_layout =
        ctx.device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Image Filter Bind Group Layout"),
                entries: &[
                    // @binding(0): 입력 텍스처 (읽기)
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    // @binding(1): 출력 스토리지 텍스처 (쓰기)
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });

    let pipeline_layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Image Filter Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout],
            immediate_size: 0,
            
        });

    // 각 필터별 파이프라인 생성
    let grayscale_pipeline = create_pipeline(&ctx.device, &pipeline_layout, &shader_module, "grayscale");
    let invert_pipeline = create_pipeline(&ctx.device, &pipeline_layout, &shader_module, "invert");
    let sepia_pipeline = create_pipeline(&ctx.device, &pipeline_layout, &shader_module, "sepia");
    println!("  ✓ 3개의 필터 파이프라인 생성 완료\n");

    // Bind Group 생성
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Image Filter Bind Group"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&input_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&output_view),
            },
        ],
    });

    // 워크그룹 수 계산
    let workgroup_count_x = (width + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
    let workgroup_count_y = (height + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
    println!("[5단계] 필터 적용...");
    println!("  워크그룹: {}x{} (총 {} 워크그룹)",
             workgroup_count_x, workgroup_count_y,
             workgroup_count_x * workgroup_count_y);

    // ========================================================================
    // 5단계: 각 필터 실행 및 결과 저장
    // ========================================================================

    // 결과 읽기용 버퍼
    let output_buffer_size = (width * height * 4) as u64;
    let output_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Output Buffer"),
        size: output_buffer_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    // 그레이스케일 필터
    println!("\n  [그레이스케일 필터]");
    run_filter(
        &ctx,
        &grayscale_pipeline,
        &bind_group,
        &output_texture,
        &output_buffer,
        width,
        height,
        workgroup_count_x,
        workgroup_count_y,
        "output_grayscale.png",
    );

    // 반전 필터
    println!("  [반전 필터]");
    run_filter(
        &ctx,
        &invert_pipeline,
        &bind_group,
        &output_texture,
        &output_buffer,
        width,
        height,
        workgroup_count_x,
        workgroup_count_y,
        "output_invert.png",
    );

    // 세피아 필터
    println!("  [세피아 필터]");
    run_filter(
        &ctx,
        &sepia_pipeline,
        &bind_group,
        &output_texture,
        &output_buffer,
        width,
        height,
        workgroup_count_x,
        workgroup_count_y,
        "output_sepia.png",
    );

    println!("\n===========================================");
    println!("이미지 프로세싱 완료!");
    println!("생성된 파일:");
    println!("  - output_original.png (원본)");
    println!("  - output_grayscale.png (그레이스케일)");
    println!("  - output_invert.png (색상 반전)");
    println!("  - output_sepia.png (세피아)");
    println!("===========================================");
}

/// 컴퓨트 파이프라인 생성 헬퍼 함수
fn create_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(&format!("{} Pipeline", entry_point)),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// 필터 실행 및 결과 저장
fn run_filter(
    ctx: &GpuContext,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    output_texture: &wgpu::Texture,
    output_buffer: &wgpu::Buffer,
    width: u32,
    height: u32,
    workgroup_count_x: u32,
    workgroup_count_y: u32,
    output_path: &str,
) {
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Filter Encoder"),
        });

    // Compute Pass 실행
    {
        let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Filter Compute Pass"),
            timestamp_writes: None,
        });
        compute_pass.set_pipeline(pipeline);
        compute_pass.set_bind_group(0, bind_group, &[]);
        compute_pass.dispatch_workgroups(workgroup_count_x, workgroup_count_y, 1);
    }

    // 결과 텍스처를 버퍼로 복사
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: output_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: output_buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * width),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );

    ctx.queue.submit(Some(encoder.finish()));

    // 버퍼 읽기
    let buffer_slice = output_buffer.slice(..);
    buffer_slice.map_async(wgpu::MapMode::Read, |_| {});
    ctx.wait_for_gpu();

    let data = buffer_slice.get_mapped_range();
    save_image(&data, width, height, output_path);
    drop(data);
    output_buffer.unmap();

    println!("    ✓ 저장 완료: {}", output_path);
}

/// 테스트 이미지 생성 (그라데이션 + 원 패턴)
fn generate_test_image(width: u32, height: u32) -> Vec<u8> {
    let mut data = Vec::with_capacity((width * height * 4) as usize);

    let center_x = width as f32 / 2.0;
    let center_y = height as f32 / 2.0;
    let max_radius = (width.min(height) as f32) / 2.0;

    for y in 0..height {
        for x in 0..width {
            // 중심으로부터의 거리 계산
            let dx = x as f32 - center_x;
            let dy = y as f32 - center_y;
            let distance = (dx * dx + dy * dy).sqrt();

            // 그라데이션 배경
            let bg_r = (x as f32 / width as f32 * 255.0) as u8;
            let bg_g = (y as f32 / height as f32 * 255.0) as u8;
            let bg_b = 128u8;

            // 동심원 패턴
            let ring = ((distance / 20.0).sin() * 0.5 + 0.5) * 255.0;

            // 중심 원 (빨간색)
            let (r, g, b) = if distance < max_radius * 0.3 {
                (255, (ring * 0.5) as u8, (ring * 0.5) as u8) // 빨간 원
            } else if distance < max_radius * 0.6 {
                ((ring * 0.5) as u8, 255, (ring * 0.5) as u8) // 초록 링
            } else if distance < max_radius * 0.9 {
                ((ring * 0.5) as u8, (ring * 0.5) as u8, 255) // 파란 링
            } else {
                (bg_r, bg_g, bg_b) // 배경
            };

            data.push(r);
            data.push(g);
            data.push(b);
            data.push(255); // Alpha
        }
    }

    data
}

/// 이미지 저장
fn save_image(data: &[u8], width: u32, height: u32, path: &str) {
    let img: ImageBuffer<Rgba<u8>, _> =
        ImageBuffer::from_raw(width, height, data.to_vec()).unwrap();
    img.save(path).unwrap();
}
