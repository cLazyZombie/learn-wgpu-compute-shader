//! # Exercise 5: Conway's Game of Life - 셀룰러 오토마타
//!
//! 이 예제는 GPU Compute Shader를 사용하여 Game of Life를 실시간으로 시뮬레이션합니다.
//!
//! ## 학습 목표
//! - Ping-Pong 버퍼링 (더블 버퍼링) 패턴
//! - Compute Shader와 Render Pipeline 통합
//! - winit 이벤트 루프와 wgpu 연동
//! - 실시간 시뮬레이션 구현
//!
//! ## Game of Life 규칙
//!
//! 1. 살아있는 셀이 2~3개의 이웃을 가지면 생존
//! 2. 살아있는 셀이 2개 미만 또는 3개 초과 이웃을 가지면 사망
//! 3. 죽은 셀이 정확히 3개의 이웃을 가지면 탄생
//!
//! ## Ping-Pong 버퍼링이란?
//!
//! 두 개의 버퍼를 번갈아 사용하는 패턴:
//! - 프레임 N: 버퍼 A에서 읽고 → 버퍼 B에 쓰기
//! - 프레임 N+1: 버퍼 B에서 읽고 → 버퍼 A에 쓰기
//!
//! 이렇게 하면 모든 셀이 "동시에" 업데이트되는 효과를 얻을 수 있습니다.
//!
//! ## 실행 방법
//! ```bash
//! cargo run --bin exercise5
//! ```
//!
//! ## 조작법
//! - Space: 일시정지/재개
//! - R: 랜덤 재시작
//! - P: 현재 화면을 PNG로 저장
//! - ESC: 종료

use rand::Rng;
use std::sync::Arc;
use winit::{
    application::ApplicationHandler,
    event::{ElementState, KeyEvent, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

// 격자 크기 (셰이더와 일치해야 함!)
const GRID_WIDTH: u32 = 256;
const GRID_HEIGHT: u32 = 256;
const WORKGROUP_SIZE: u32 = 16;

fn main() {
    env_logger::init();
    println!("===========================================");
    println!("Exercise 5: Conway's Game of Life");
    println!("===========================================\n");
    println!("조작법:");
    println!("  Space: 일시정지/재개");
    println!("  R: 랜덤 재시작");
    println!("  P: 현재 화면을 PNG로 저장");
    println!("  ESC: 종료\n");

    // winit 이벤트 루프 생성
    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);

    // 애플리케이션 생성 및 실행
    let mut app = App::default();
    event_loop.run_app(&mut app).unwrap();
}

/// 애플리케이션 상태
#[derive(Default)]
struct App {
    state: Option<State>,
}

/// GPU 상태 및 시뮬레이션 데이터
struct State {
    window: Arc<Window>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,

    // Compute Pipeline
    update_pipeline: wgpu::ComputePipeline,
    render_pipeline: wgpu::ComputePipeline,

    // 버퍼 (Ping-Pong)
    cell_buffer_a: wgpu::Buffer,
    cell_buffer_b: wgpu::Buffer,
    bind_group_a: wgpu::BindGroup, // A → B
    bind_group_b: wgpu::BindGroup, // B → A

    // 렌더링용 텍스처
    render_texture: wgpu::Texture,
    render_bind_group_a: wgpu::BindGroup,
    render_bind_group_b: wgpu::BindGroup,

    // Blit 파이프라인 (텍스처 → 화면)
    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_group: wgpu::BindGroup,

    // 스크린샷용 버퍼
    screenshot_buffer: wgpu::Buffer,

    // 시뮬레이션 상태
    frame: u32,
    paused: bool,
}

impl State {
    async fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();

        // ====================================================================
        // GPU 초기화
        // ====================================================================
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let surface = instance.create_surface(window.clone()).unwrap();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                compatible_surface: Some(&surface),
                ..Default::default()
            })
            .await
            .unwrap();

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .unwrap();

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps.formats[0];
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width,
            height: size.height,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        println!("GPU: {}", adapter.get_info().name);
        println!("격자 크기: {}x{}", GRID_WIDTH, GRID_HEIGHT);

        // ====================================================================
        // 초기 셀 상태 생성 (랜덤)
        // ====================================================================
        let initial_state = generate_random_state();

        // 두 개의 버퍼 생성 (Ping-Pong)
        use wgpu::util::DeviceExt;
        let cell_buffer_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Cell Buffer A"),
            contents: bytemuck::cast_slice(&initial_state),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let cell_buffer_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Cell Buffer B"),
            contents: bytemuck::cast_slice(&initial_state),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        // ====================================================================
        // Compute 셰이더 로드
        // ====================================================================
        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Game of Life Compute Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/exercise5.wgsl").into()),
        });

        // ====================================================================
        // 렌더링용 텍스처
        // ====================================================================
        let render_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Render Texture"),
            size: wgpu::Extent3d {
                width: GRID_WIDTH,
                height: GRID_HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let render_texture_view = render_texture.create_view(&Default::default());

        // ====================================================================
        // Bind Group Layout (Update)
        // ====================================================================
        let update_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Update Bind Group Layout"),
                entries: &[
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

        // Bind Group Layout (Render)
        let render_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Render Bind Group Layout"),
                entries: &[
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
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

        // ====================================================================
        // Compute Pipelines
        // ====================================================================
        let update_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Update Pipeline Layout"),
                bind_group_layouts: &[&update_bind_group_layout],
                immediate_size: 0,
            });

        let update_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Update Pipeline"),
            layout: Some(&update_pipeline_layout),
            module: &compute_shader,
            entry_point: Some("update"),
            compilation_options: Default::default(),
            cache: None,
        });

        let render_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Render Pipeline Layout"),
                bind_group_layouts: &[&render_bind_group_layout],
                immediate_size: 0,
            });

        let render_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Render Pipeline"),
            layout: Some(&render_pipeline_layout),
            module: &compute_shader,
            entry_point: Some("render"),
            compilation_options: Default::default(),
            cache: None,
        });

        // ====================================================================
        // Bind Groups (Ping-Pong)
        // ====================================================================
        let bind_group_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Bind Group A→B"),
            layout: &update_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cell_buffer_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cell_buffer_b.as_entire_binding(),
                },
            ],
        });

        let bind_group_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Bind Group B→A"),
            layout: &update_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cell_buffer_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cell_buffer_a.as_entire_binding(),
                },
            ],
        });

        // Render Bind Groups
        let render_bind_group_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Render Bind Group A"),
            layout: &render_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cell_buffer_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&render_texture_view),
                },
            ],
        });

        let render_bind_group_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Render Bind Group B"),
            layout: &render_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cell_buffer_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&render_texture_view),
                },
            ],
        });

        // ====================================================================
        // Blit 파이프라인 (텍스처를 화면에 그리기)
        // ====================================================================
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Blit Shader"),
            source: wgpu::ShaderSource::Wgsl(BLIT_SHADER.into()),
        });

        let blit_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Blit Bind Group Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let blit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Blit Pipeline Layout"),
            bind_group_layouts: &[&blit_bind_group_layout],
            immediate_size: 0,
        });

        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Blit Pipeline"),
            layout: Some(&blit_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let blit_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Blit Bind Group"),
            layout: &blit_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&render_texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        // ====================================================================
        // 스크린샷용 버퍼 생성
        // ====================================================================
        // 텍스처를 CPU로 읽어오려면 COPY_DST가 아닌 MAP_READ 버퍼가 필요
        // RGBA8 = 4 bytes per pixel
        let bytes_per_row = Self::aligned_bytes_per_row(GRID_WIDTH);
        let screenshot_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Screenshot Buffer"),
            size: (bytes_per_row * GRID_HEIGHT) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Self {
            window,
            device,
            queue,
            surface,
            surface_config,
            update_pipeline,
            render_pipeline,
            cell_buffer_a,
            cell_buffer_b,
            bind_group_a,
            bind_group_b,
            render_texture,
            render_bind_group_a,
            render_bind_group_b,
            blit_pipeline,
            blit_bind_group,
            screenshot_buffer,
            frame: 0,
            paused: false,
        }
    }

    /// wgpu는 텍스처 복사 시 행 바이트가 256의 배수여야 함
    fn aligned_bytes_per_row(width: u32) -> u32 {
        let bytes_per_pixel = 4u32; // RGBA8
        let unaligned = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        (unaligned + align - 1) / align * align
    }

    fn render(&mut self) {
        let output = self.surface.get_current_texture().unwrap();
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Game of Life Encoder"),
            });

        let workgroup_count_x = (GRID_WIDTH + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
        let workgroup_count_y = (GRID_HEIGHT + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;

        // Ping-Pong: 짝수 프레임은 A→B, 홀수 프레임은 B→A
        let (update_bind_group, render_bind_group) = if self.frame % 2 == 0 {
            (&self.bind_group_a, &self.render_bind_group_b)
        } else {
            (&self.bind_group_b, &self.render_bind_group_a)
        };

        // 1. 셀 상태 업데이트 (일시정지 중이 아닐 때만)
        if !self.paused {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Update Pass"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&self.update_pipeline);
            compute_pass.set_bind_group(0, update_bind_group, &[]);
            compute_pass.dispatch_workgroups(workgroup_count_x, workgroup_count_y, 1);
        }

        // 2. 셀 상태를 텍스처로 렌더링
        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Render to Texture Pass"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&self.render_pipeline);
            compute_pass.set_bind_group(0, render_bind_group, &[]);
            compute_pass.dispatch_workgroups(workgroup_count_x, workgroup_count_y, 1);
        }

        // 3. 텍스처를 화면에 그리기
        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Blit Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            render_pass.set_pipeline(&self.blit_pipeline);
            render_pass.set_bind_group(0, &self.blit_bind_group, &[]);
            render_pass.draw(0..3, 0..1);
        }

        self.queue.submit(Some(encoder.finish()));
        output.present();

        if !self.paused {
            self.frame += 1;
        }
    }

    fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.surface_config.width = new_size.width;
            self.surface_config.height = new_size.height;
            self.surface.configure(&self.device, &self.surface_config);
        }
    }

    fn reset(&mut self) {
        let new_state = generate_random_state();
        self.queue
            .write_buffer(&self.cell_buffer_a, 0, bytemuck::cast_slice(&new_state));
        self.queue
            .write_buffer(&self.cell_buffer_b, 0, bytemuck::cast_slice(&new_state));
        self.frame = 0;
        println!("랜덤 재시작!");
    }

    /// 현재 render_texture를 PNG로 저장
    fn save_screenshot(&self) {
        let bytes_per_row = Self::aligned_bytes_per_row(GRID_WIDTH);

        // 텍스처 → 버퍼 복사
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Screenshot Encoder"),
            });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.render_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.screenshot_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(GRID_HEIGHT),
                },
            },
            wgpu::Extent3d {
                width: GRID_WIDTH,
                height: GRID_HEIGHT,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(Some(encoder.finish()));

        // 버퍼 매핑 및 읽기
        let buffer_slice = self.screenshot_buffer.slice(..);
        buffer_slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });

        let data = buffer_slice.get_mapped_range();

        // 패딩 제거하면서 이미지 데이터 추출
        let bytes_per_pixel = 4u32;
        let unpadded_bytes_per_row = GRID_WIDTH * bytes_per_pixel;
        let mut image_data = Vec::with_capacity((unpadded_bytes_per_row * GRID_HEIGHT) as usize);

        for row in 0..GRID_HEIGHT {
            let start = (row * bytes_per_row) as usize;
            let end = start + unpadded_bytes_per_row as usize;
            image_data.extend_from_slice(&data[start..end]);
        }

        drop(data);
        self.screenshot_buffer.unmap();

        // PNG로 저장
        let filename = format!("game_of_life_frame_{}.png", self.frame);
        image::save_buffer(
            &filename,
            &image_data,
            GRID_WIDTH,
            GRID_HEIGHT,
            image::ColorType::Rgba8,
        )
        .unwrap();

        println!("스크린샷 저장: {}", filename);
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title("Game of Life - wgpu Compute Shader")
                        .with_inner_size(winit::dpi::PhysicalSize::new(800, 800)),
                )
                .unwrap(),
        );

        self.state = Some(pollster::block_on(State::new(window)));
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = &mut self.state else {
            return;
        };

        match event {
            WindowEvent::CloseRequested => {
                println!("\n프로그램 종료");
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                state.resize(size);
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(key),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => match key {
                KeyCode::Escape => {
                    event_loop.exit();
                }
                KeyCode::Space => {
                    state.paused = !state.paused;
                    println!(
                        "{}",
                        if state.paused {
                            "일시정지"
                        } else {
                            "재개"
                        }
                    );
                }
                KeyCode::KeyR => {
                    state.reset();
                }
                KeyCode::KeyP => {
                    state.save_screenshot();
                }
                _ => {}
            },
            WindowEvent::RedrawRequested => {
                state.render();
                state.window.request_redraw();
            }
            _ => {}
        }
    }
}

/// 랜덤 초기 상태 생성
fn generate_random_state() -> Vec<u32> {
    let mut rng = rand::thread_rng();
    (0..(GRID_WIDTH * GRID_HEIGHT))
        .map(|_| if rng.gen::<f32>() > 0.7 { 1u32 } else { 0u32 })
        .collect()
}

/// Blit 셰이더 (텍스처를 화면에 그리기)
const BLIT_SHADER: &str = r#"
// 풀스크린 삼각형 버텍스 셰이더
// 클립 좌표에서 화면을 덮는 큰 삼각형 생성
@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    // 3개의 버텍스로 화면을 덮는 삼각형 생성
    // 버텍스 0: (-1, -1), 버텍스 1: (3, -1), 버텍스 2: (-1, 3)
    let x = f32(i32(vertex_index) / 2) * 4.0 - 1.0;
    let y = f32(i32(vertex_index) % 2) * 4.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@group(0) @binding(0) var t_texture: texture_2d<f32>;
@group(0) @binding(1) var s_sampler: sampler;

// 프래그먼트 셰이더
@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    // 화면 좌표를 UV 좌표로 변환
    let dimensions = vec2<f32>(textureDimensions(t_texture));
    let screen_size = vec2<f32>(800.0, 800.0);  // 고정 크기 (간단화)
    let uv = pos.xy / screen_size;
    return textureSample(t_texture, s_sampler, uv);
}
"#;
