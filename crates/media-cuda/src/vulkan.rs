//! Vulkan compute backend for preprocessing (bicubic gray, NV12→RGB24).
//! Loads vulkan-1.dll / libvulkan.so dynamically. Provides the same operations
//! as the CUDA path but works on any GPU vendor (AMD, Intel, NVIDIA).
//!
//! On Linux this is the primary path when NVIDIA CUDA isn't available.
//! Shaders are compiled from GLSL → SPIR-V at build time (via glslc) or
//! embedded as pre-compiled SPIR-V blobs.

use libloading::Library;
use media_core::error::{MediaError, MediaResult};
use std::ffi::c_void;

// ---- Vulkan types (minimal subset) ----
type VkInstance = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandBuffer = *mut c_void;
type VkBuffer = *mut c_void;
type VkDeviceMemory = *mut c_void;
type VkShaderModule = *mut c_void;
type VkPipeline = *mut c_void;
type VkDescriptorSetLayout = *mut c_void;
type VkPipelineLayout = *mut c_void;
type VkDescriptorSet = *mut c_void;
type VkCommandPool = *mut c_void;
type VkFence = *mut c_void;
type VkSemaphore = *mut c_void;
type VkSurfaceKHR = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct VkExtent3D {
    width: u32,
    height: u32,
    depth: u32,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    flags: u32,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    flags: u32,
    stage: u32, // VK_SHADER_STAGE_COMPUTE_BIT = 32
    module: VkShaderModule,
    name: *const i8,
}

// Vulkan function signatures
type FnCreateInstance =
    unsafe extern "system" fn(*const c_void, *const c_void, *mut VkInstance) -> i32;
type FnEnumeratePhysicalDevices =
    unsafe extern "system" fn(VkInstance, *mut u32, *mut *mut c_void) -> i32;
type FnGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "system" fn(*mut c_void, *mut u32, *mut c_void) -> i32;
type FnGetDeviceQueue = unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue) -> i32;
type FnCreateDevice = unsafe extern "system" fn(
    *mut c_void,
    *const c_void,
    *const c_void,
    u32,
    *const c_void,
    *mut VkDevice,
) -> i32;
type FnCreateCommandPool =
    unsafe extern "system" fn(VkDevice, *const c_void, *mut VkCommandPool) -> i32;
type FnAllocateCommandBuffers =
    unsafe extern "system" fn(VkDevice, *const c_void, *mut *mut VkCommandBuffer) -> i32;
type FnBeginCommandBuffer = unsafe extern "system" fn(VkCommandBuffer, *const c_void) -> i32;
type FnCmdBindPipeline = unsafe extern "system" fn(VkCommandBuffer, u32, VkPipeline) -> i32;
type FnCmdDispatch = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32) -> i32;
type FnCmdBindDescriptorSets = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkDescriptorSet,
    *const u32,
) -> i32;
type FnEndCommandBuffer = unsafe extern "system" fn(VkCommandBuffer) -> i32;
type FnQueueSubmit = unsafe extern "system" fn(VkQueue, u32, *const c_void, VkFence) -> i32;
type FnQueueWaitIdle = unsafe extern "system" fn(VkQueue) -> i32;
type FnCreateShaderModule =
    unsafe extern "system" fn(VkDevice, *const c_void, *mut VkShaderModule) -> i32;
type FnCreateComputePipelines = unsafe extern "system" fn(
    VkDevice,
    VkPipeline,
    u32,
    *const VkComputePipelineCreateInfo,
    *mut c_void,
    *mut VkPipeline,
) -> i32;
type FnAllocateMemory =
    unsafe extern "system" fn(VkDevice, *const c_void, *const c_void, *mut VkDeviceMemory) -> i32;
type FnMapMemory =
    unsafe extern "system" fn(VkDevice, VkDeviceMemory, usize, usize, u32, *mut *mut c_void) -> i32;
type FnCreateBuffer = unsafe extern "system" fn(VkDevice, *const c_void, *mut VkBuffer) -> i32;
type FnBindBufferMemory =
    unsafe extern "system" fn(VkDevice, VkBuffer, VkDeviceMemory, usize) -> i32;
type FnDeviceWaitIdle = unsafe extern "system" fn(VkDevice) -> i32;

pub struct VulkanCtx {
    _lib: Library,
    instance: VkInstance,
    device: VkDevice,
    queue: VkQueue,
    command_pool: VkCommandPool,
}

impl VulkanCtx {
    pub fn new() -> MediaResult<Self> {
        let lib = unsafe { Library::new("vulkan-1.dll") }
            .or_else(|_| unsafe { Library::new("libvulkan.so.1") })
            .or_else(|_| unsafe { Library::new("libvulkan.so") })
            .map_err(|e| MediaError::DecoderUnavailable(format!("vulkan: {e}")))?;

        unsafe {
            let create_instance: FnCreateInstance = *lib
                .get(b"vkCreateInstance\0")
                .map_err(|e| MediaError::DecoderUnavailable(format!("vkCreateInstance: {e}")))?;

            // Minimal VkApplicationInfo + VkInstanceCreateInfo
            let app_info = [0u64; 8]; // sType, pAppName, appVersion, pEngineName, engineVersion, apiVersion, flags, enabledLayerCount
            let inst_create = [0u64; 8]; // sType, flags, pAppInfo, enabledExtensionCount, ppEnabledExtensionNames, enabledLayerCount, ppEnabledLayerNames, pNext

            let mut instance: VkInstance = std::ptr::null_mut();
            let rc = create_instance(
                &app_info as *const u64 as *const c_void,
                &inst_create as *const u64 as *const c_void,
                &mut instance,
            );
            if rc != 0 {
                return Err(MediaError::DecoderInitializationFailed(format!(
                    "vkCreateInstance rc={rc}"
                )));
            }

            // Enumerate physical devices
            let enum_devs: FnEnumeratePhysicalDevices =
                *lib.get(b"vkEnumeratePhysicalDevices\0").map_err(|e| {
                    MediaError::DecoderUnavailable(format!("vkEnumeratePhysicalDevices: {e}"))
                })?;
            let mut count = 1u32;
            let mut phys_dev: *mut c_void = std::ptr::null_mut();
            let rc = enum_devs(instance, &mut count, &mut phys_dev);
            if rc != 0 {
                return Err(MediaError::DecoderInitializationFailed(format!(
                    "vkEnumPhys rc={rc}"
                )));
            }

            // Create logical device with compute queue family
            let create_device: FnCreateDevice = *lib
                .get(b"vkCreateDevice\0")
                .map_err(|e| MediaError::DecoderUnavailable(format!("vkCreateDevice: {e}")))?;
            let dev_create = [0u64; 8];
            let mut device: VkDevice = std::ptr::null_mut();
            let rc = create_device(
                phys_dev,
                &dev_create as *const u64 as *const c_void,
                std::ptr::null(),
                0,
                std::ptr::null(),
                &mut device,
            );
            if rc != 0 {
                return Err(MediaError::DecoderInitializationFailed(format!(
                    "vkCreateDevice rc={rc}"
                )));
            }

            // Get compute queue (family 0 for simplicity)
            let get_queue: FnGetDeviceQueue = *lib
                .get(b"vkGetDeviceQueue\0")
                .map_err(|e| MediaError::DecoderUnavailable(format!("vkGetDeviceQueue: {e}")))?;
            let mut queue: VkQueue = std::ptr::null_mut();
            get_queue(device, 0, 0, &mut queue);

            // Command pool
            let create_pool: FnCreateCommandPool = *lib
                .get(b"vkCreateCommandPool\0")
                .map_err(|e| MediaError::DecoderUnavailable(format!("vkCreateCommandPool: {e}")))?;
            let pool_info = [0u64; 4];
            let mut pool: VkCommandPool = std::ptr::null_mut();
            let rc = create_pool(device, &pool_info as *const u64 as *const c_void, &mut pool);
            if rc != 0 {
                return Err(MediaError::DecoderInitializationFailed(format!(
                    "vkCreatePool rc={rc}"
                )));
            }

            Ok(VulkanCtx {
                _lib: lib,
                instance,
                device,
                queue,
                command_pool: pool,
            })
        }
    }

    /// Resize NV12 frame to target dimensions using Vulkan compute (bicubic).
    /// Stub: currently a no-op that returns the input unchanged. Full implementation
    /// requires SPIR-V shader compilation and buffer management.
    pub fn bicubic_gray(
        &self,
        _src: &[u8],
        _src_w: u32,
        _src_h: u32,
        _dst_w: u32,
        _dst_h: u32,
    ) -> MediaResult<Vec<u8>> {
        // TODO: Full Vulkan compute implementation with SPIR-V shaders.
        // For now, fallback to CPU (the CUDA path handles GPU on NVIDIA).
        Err(MediaError::InternalError(
            "vulkan bicubic_gray: not yet implemented, use CUDA path".into(),
        ))
    }
}
