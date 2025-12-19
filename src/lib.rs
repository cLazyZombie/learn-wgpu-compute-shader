//! # wgpu Compute Shader 학습 라이브러리
//!
//! 이 모듈은 모든 Exercise에서 공통으로 사용하는 GPU 초기화 코드를 제공합니다.
//!
//! ## GPU 컴퓨팅의 기본 개념
//!
//! GPU(Graphics Processing Unit)는 원래 그래픽 렌더링을 위해 설계되었지만,
//! 수천 개의 코어를 가지고 있어 병렬 연산에 매우 효율적입니다.
//!
//! ### wgpu란?
//! wgpu는 Rust로 작성된 크로스 플랫폼 그래픽/컴퓨트 라이브러리입니다.
//! - Vulkan, Metal, DirectX 12, WebGPU 등 다양한 백엔드 지원
//! - 안전하고 이식성 있는 GPU 프로그래밍 가능
//!
//! ### 주요 구성 요소
//! - **Instance**: wgpu의 진입점, 어댑터를 요청할 때 사용
//! - **Adapter**: 물리적 GPU를 나타냄 (예: NVIDIA RTX 4090)
//! - **Device**: 논리적 GPU 연결, 리소스 생성에 사용
//! - **Queue**: GPU에 명령을 제출하는 큐

use std::borrow::Cow;

/// GPU 컨텍스트 - wgpu의 핵심 객체들을 담고 있는 구조체
///
/// Compute Shader를 실행하기 위해 필요한 모든 wgpu 객체를 포함합니다.
pub struct GpuContext {
    /// wgpu 인스턴스 - 라이브러리의 진입점
    /// 어댑터를 요청하고 서피스를 생성하는 데 사용
    pub instance: wgpu::Instance,

    /// 어댑터 - 물리적 GPU를 나타냄
    /// GPU의 특성(이름, 벤더, 지원 기능 등)을 조회할 수 있음
    pub adapter: wgpu::Adapter,

    /// 디바이스 - 논리적 GPU 연결
    /// 버퍼, 텍스처, 파이프라인 등 모든 GPU 리소스를 생성
    pub device: wgpu::Device,

    /// 큐 - GPU 명령 제출용
    /// CommandBuffer를 GPU에 전송하여 실행
    pub queue: wgpu::Queue,
}

impl GpuContext {
    /// 새로운 GPU 컨텍스트를 비동기로 생성합니다.
    ///
    /// # 초기화 과정
    /// 1. Instance 생성 - wgpu 라이브러리 초기화
    /// 2. Adapter 요청 - 사용할 GPU 선택
    /// 3. Device/Queue 요청 - GPU와의 통신 채널 확보
    ///
    /// # 예시
    /// ```rust
    /// let ctx = pollster::block_on(GpuContext::new());
    /// ```
    pub async fn new() -> Self {
        // ========================================
        // 1단계: Instance 생성
        // ========================================
        // Instance는 wgpu의 진입점입니다.
        // InstanceDescriptor를 통해 백엔드(Vulkan, Metal, DX12 등)를 선택할 수 있습니다.
        // Instance는 기본 설정으로 생성 (wgpu 28.0 API)
        let instance = wgpu::Instance::default();

        // ========================================
        // 2단계: Adapter 요청
        // ========================================
        // Adapter는 실제 GPU 하드웨어를 나타냅니다.
        // 여러 GPU가 있는 경우, 여기서 원하는 GPU를 선택할 수 있습니다.
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                // HighPerformance: 성능 우선 (외장 GPU 선호)
                // LowPower: 전력 효율 우선 (내장 GPU 선호)
                power_preference: wgpu::PowerPreference::HighPerformance,
                // 특정 서피스와 호환되는 어댑터 요청 (여기서는 None)
                compatible_surface: None,
                // 소프트웨어 렌더러 강제 사용 여부
                force_fallback_adapter: false,
            })
            .await
            .expect("GPU 어댑터를 찾을 수 없습니다. GPU가 설치되어 있는지 확인하세요.");

        // 어댑터 정보 출력 (디버깅용)
        let info = adapter.get_info();
        log::info!("사용 중인 GPU: {}", info.name);
        log::info!("GPU 벤더: {:?}", info.vendor);
        log::info!("GPU 백엔드: {:?}", info.backend);

        // ========================================
        // 3단계: Device와 Queue 요청
        // ========================================
        // Device: GPU 리소스 생성 (버퍼, 셰이더, 파이프라인 등)
        // Queue: GPU에 명령을 제출
        // wgpu 28.0에서는 기본 설정으로 디바이스 요청
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .expect("GPU 디바이스를 생성할 수 없습니다.");

        Self {
            instance,
            adapter,
            device,
            queue,
        }
    }

    /// WGSL 셰이더 소스로부터 셰이더 모듈을 생성합니다.
    ///
    /// # 매개변수
    /// - `label`: 셰이더 모듈의 라벨 (디버깅용)
    /// - `source`: WGSL 셰이더 소스 코드
    ///
    /// # WGSL이란?
    /// WebGPU Shading Language의 약자로, WebGPU와 wgpu에서 사용하는 셰이더 언어입니다.
    /// GLSL, HLSL과 비슷하지만 Rust와 유사한 문법을 가지고 있습니다.
    pub fn create_shader_module(&self, label: &str, source: &str) -> wgpu::ShaderModule {
        self.device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
            })
    }

    /// 스토리지 버퍼를 생성합니다.
    ///
    /// # 스토리지 버퍼란?
    /// GPU에서 읽고 쓸 수 있는 대용량 데이터 버퍼입니다.
    /// Compute Shader에서 입력 데이터를 읽고 결과를 쓰는 데 주로 사용됩니다.
    ///
    /// # 매개변수
    /// - `label`: 버퍼 라벨 (디버깅용)
    /// - `data`: 초기 데이터 (bytemuck으로 변환 가능해야 함)
    /// - `read_only`: true면 GPU에서만 읽기 가능, false면 읽기/쓰기 모두 가능
    pub fn create_storage_buffer<T: bytemuck::Pod>(
        &self,
        label: &str,
        data: &[T],
        read_only: bool,
    ) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;

        // 버퍼 용도 설정
        let mut usage = wgpu::BufferUsages::STORAGE;
        if !read_only {
            // 읽기/쓰기 버퍼는 CPU에서 읽을 수 있도록 COPY_SRC 추가
            usage |= wgpu::BufferUsages::COPY_SRC;
        }

        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage,
        })
    }

    /// 스테이징 버퍼를 생성합니다.
    ///
    /// # 스테이징 버퍼란?
    /// GPU의 결과를 CPU로 읽어오기 위한 중간 버퍼입니다.
    /// GPU 메모리는 직접 CPU에서 접근할 수 없기 때문에,
    /// 결과를 먼저 스테이징 버퍼로 복사한 후 CPU에서 읽습니다.
    ///
    /// # 매개변수
    /// - `label`: 버퍼 라벨
    /// - `size`: 버퍼 크기 (바이트)
    pub fn create_staging_buffer(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            // MAP_READ: CPU에서 읽기 가능
            // COPY_DST: GPU에서 데이터를 복사해올 수 있음
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// GPU 작업이 완료될 때까지 대기합니다.
    ///
    /// 버퍼 매핑 등 비동기 작업이 완료되려면 device.poll()을 호출해야 합니다.
    /// wgpu 28.0에서는 PollType::Wait에 필드가 추가되었습니다.
    pub fn wait_for_gpu(&self) {
        // submission_index: None = 가장 최근 제출 대기
        // timeout: None = 무한 대기
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
    }
}


/// 버퍼의 내용을 동기적으로 CPU로 읽어옵니다 (pollster 사용).
///
/// `read_buffer`의 동기 버전입니다.
pub fn read_buffer_sync<T: bytemuck::Pod>(
    ctx: &GpuContext,
    source: &wgpu::Buffer,
    staging: &wgpu::Buffer,
    size: u64,
) -> Vec<T> {
    // 1. 복사 명령 인코딩
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Read Buffer Encoder"),
        });

    encoder.copy_buffer_to_buffer(source, 0, staging, 0, size);

    // 2. 명령 제출
    ctx.queue.submit(Some(encoder.finish()));

    // 3. 스테이징 버퍼 매핑
    let buffer_slice = staging.slice(..);
    buffer_slice.map_async(wgpu::MapMode::Read, |_| {});

    // 4. GPU 작업 완료 대기
    ctx.wait_for_gpu();

    // 5. 데이터 읽기
    let data = buffer_slice.get_mapped_range();
    let result: Vec<T> = bytemuck::cast_slice(&data).to_vec();

    // 6. 매핑 해제
    drop(data);
    staging.unmap();

    result
}

/// 워크그룹 수를 계산합니다.
///
/// # GPU 병렬 처리 개념
///
/// GPU에서 작업을 실행할 때, 작업은 "워크그룹"이라는 단위로 나뉩니다.
/// 각 워크그룹은 여러 개의 "스레드"(또는 "invocation")를 포함합니다.
///
/// 예를 들어:
/// - 데이터 크기: 1000개
/// - 워크그룹 크기: 64 (셰이더에서 @workgroup_size(64)로 정의)
/// - 필요한 워크그룹 수: ceil(1000 / 64) = 16
///
/// # 매개변수
/// - `data_size`: 처리할 데이터 크기
/// - `workgroup_size`: 워크그룹당 스레드 수
///
/// # 반환값
/// 필요한 워크그룹 수
pub fn calculate_workgroup_count(data_size: u32, workgroup_size: u32) -> u32 {
    // 올림 나눗셈: (a + b - 1) / b
    (data_size + workgroup_size - 1) / workgroup_size
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_workgroup_count() {
        assert_eq!(calculate_workgroup_count(64, 64), 1);
        assert_eq!(calculate_workgroup_count(65, 64), 2);
        assert_eq!(calculate_workgroup_count(128, 64), 2);
        assert_eq!(calculate_workgroup_count(1000, 64), 16);
    }
}
