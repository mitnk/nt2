//! Thin layer over Metal: device, buffers and a concurrent compute encoder.

use std::{
    cell::{Ref, RefCell},
    collections::BTreeMap,
    ffi::c_void,
    ptr::NonNull,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use dispatch2::DispatchData;
use objc2::{
    rc::{Retained, autoreleasepool},
    runtime::ProtocolObject,
};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLAllocation, MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLLibrary, MTLResidencySet,
    MTLResidencySetDescriptor, MTLResourceOptions, MTLSize,
};

use crate::container::{Element, Tensors};

const LIBRARY: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nt2.metallib"));
/// Apple silicon page size, the granularity of no-copy buffers.
const PAGE: usize = 16384;

type Object<T> = Retained<ProtocolObject<T>>;

pub struct Gpu {
    device: Object<dyn MTLDevice>,
    queue: Object<dyn MTLCommandQueue>,
    library: Object<dyn MTLLibrary>,
}

/// A shared-memory buffer.
#[derive(Clone)]
pub struct Buffer {
    raw: Object<dyn MTLBuffer>,
}

/// A buffer binding with a byte offset.
#[derive(Clone, Copy)]
pub struct Slice<'a> {
    buffer: &'a Buffer,
    offset: usize,
}

pub struct Pipeline(Object<dyn MTLComputePipelineState>);

// SAFETY: these Metal objects are documented as thread-safe; buffer contents are only reached
// while no submission is running (see `Buffer::read`).
unsafe impl Send for Gpu {}
unsafe impl Send for Buffer {}
unsafe impl Send for Pipeline {}

impl Gpu {
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().context("no Metal device")?;
        let queue = device.newCommandQueue().context("cannot create a command queue")?;
        let library = device
            .newLibraryWithData_error(&DispatchData::from_bytes(LIBRARY))
            .map_err(|e| anyhow!("cannot load shaders: {}", e.localizedDescription()))?;
        Ok(Self { device, queue, library })
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    pub fn allocated_bytes(&self) -> usize {
        self.device.currentAllocatedSize()
    }

    pub fn pipeline(&self, name: &str) -> Result<Pipeline> {
        let function = self
            .library
            .newFunctionWithName(&NSString::from_str(name))
            .with_context(|| format!("missing kernel {name}"))?;
        let state = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| anyhow!("kernel {name}: {}", e.localizedDescription()))?;
        ensure!(state.threadExecutionWidth() == 32, "kernel {name}: SIMD width is not 32");
        Ok(Pipeline(state))
    }

    /// Allocates a zero-filled buffer.
    pub fn alloc(&self, bytes: usize) -> Result<Buffer> {
        let raw = self
            .device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .with_context(|| format!("cannot allocate {bytes} bytes"))?;
        Ok(Buffer { raw })
    }

    /// Wraps the mapped weights without copying them.
    ///
    /// # Safety
    /// The weights must outlive every use of the returned buffer.
    pub unsafe fn wrap(&self, weights: &Tensors) -> Result<Buffer> {
        let bytes = weights.bytes();
        let pointer = NonNull::from(bytes).cast::<c_void>();
        ensure!(pointer.addr().get().is_multiple_of(PAGE), "weights are not page aligned");
        // SAFETY: the mapping is page aligned and extends, zero-filled, to the end of its page.
        let raw = unsafe {
            self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                pointer,
                bytes.len().next_multiple_of(PAGE),
                MTLResourceOptions::StorageModeShared,
                None,
            )
        };
        Ok(Buffer { raw: raw.context("cannot map the weights into the GPU")? })
    }

    /// Keeps `buffers` resident for all future command buffers of this queue.
    pub fn make_resident(&self, buffers: &[&Buffer]) -> Result<()> {
        let set = self
            .device
            .newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new())
            .map_err(|e| anyhow!("residency set: {}", e.localizedDescription()))?;
        for buffer in buffers {
            let allocation: &ProtocolObject<dyn MTLAllocation> =
                ProtocolObject::from_ref(&*buffer.raw);
            set.addAllocation(allocation);
        }
        set.commit();
        set.requestResidency();
        self.queue.addResidencySet(&set);
        Ok(())
    }

    /// Records dispatches for a later [`Recording::submit`].
    pub fn record(&self, record: impl FnOnce(&Encoder)) -> Result<Recording> {
        autoreleasepool(|_| {
            let open = RefCell::new(Recording::open(&self.queue)?);
            let encoder = Encoder { queue: &self.queue, open, stages: None };
            record(&encoder);
            Ok(encoder.open.into_inner())
        })
    }

    /// Runs the dispatches of `record` with every stage between barriers in its own command
    /// buffer, adding GPU times to `profile` under the stages' labels. Returns GPU seconds.
    pub fn profile(&self, profile: &mut Profile, record: impl FnOnce(&Encoder)) -> Result<f64> {
        autoreleasepool(|_| {
            let open = RefCell::new(Recording::open(&self.queue)?);
            let stages = Some(RefCell::new(Ok(Vec::new())));
            let encoder = Encoder { queue: &self.queue, open, stages };
            record(&encoder);
            let last = encoder.open.into_inner().submit().wait()?;
            let mut stages = encoder.stages.map_or_else(|| Ok(Vec::new()), RefCell::into_inner)?;
            stages.push(("last", last));
            for (label, seconds) in &stages {
                *profile.entry(label).or_default() += seconds;
            }
            Ok(stages.iter().map(|stage| stage.1).sum())
        })
    }
}

/// Labels and GPU seconds of consecutive stages.
type Stages = Vec<(&'static str, f64)>;

/// GPU seconds per stage label.
pub type Profile = BTreeMap<&'static str, f64>;

/// Dispatches that were recorded but not started. Dropping it discards them.
pub struct Recording {
    commands: Object<dyn MTLCommandBuffer>,
    encoder: Object<dyn MTLComputeCommandEncoder>,
    ended: bool,
}

impl Recording {
    fn open(queue: &ProtocolObject<dyn MTLCommandQueue>) -> Result<Self> {
        let commands = queue.commandBuffer().context("cannot create a command buffer")?;
        let encoder = commands
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .context("cannot create a compute encoder")?;
        Ok(Self { commands, encoder, ended: false })
    }

    pub fn submit(mut self) -> Submission {
        self.encoder.endEncoding();
        self.ended = true;
        self.commands.commit();
        Submission(self.commands.clone())
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        // Metal requires every encoder to be ended, even in a command buffer that never runs.
        if !self.ended {
            self.encoder.endEncoding();
        }
    }
}

// SAFETY: command buffers may be handed to another thread; only one uses them at a time.
unsafe impl Send for Recording {}

/// Work the GPU is doing.
#[must_use = "buffers must not be touched before `wait` returns"]
pub struct Submission(Object<dyn MTLCommandBuffer>);

impl Submission {
    /// Waits for completion and returns the GPU seconds spent.
    pub fn wait(self) -> Result<f64> {
        autoreleasepool(|_| {
            self.0.waitUntilCompleted();
            if self.0.status() == MTLCommandBufferStatus::Error {
                match self.0.error() {
                    Some(e) => bail!("GPU error: {}", e.localizedDescription()),
                    None => bail!("unknown GPU error"),
                }
            }
            Ok(self.0.GPUEndTime() - self.0.GPUStartTime())
        })
    }
}

impl Buffer {
    pub fn at(&self, offset: usize) -> Slice<'_> {
        assert!(offset < self.raw.length(), "binding past the end of a buffer");
        Slice { buffer: self, offset }
    }

    pub fn len(&self) -> usize {
        self.raw.length()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Contents as `T`s. Must not be called while a [`Submission`] uses the buffer.
    pub fn read<T: Element>(&self) -> &[T] {
        // SAFETY: shared storage, page aligned, valid for any bit pattern of `T`.
        unsafe {
            std::slice::from_raw_parts(
                self.raw.contents().cast().as_ptr(),
                self.len() / size_of::<T>(),
            )
        }
    }

    pub fn write<T: Element>(&mut self) -> &mut [T] {
        // SAFETY: as in `read`, and `&mut self` excludes other CPU views through this handle.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.raw.contents().cast().as_ptr(),
                self.len() / size_of::<T>(),
            )
        }
    }
}

/// Records concurrent dispatches; ordering exists only across [`Encoder::barrier`].
pub struct Encoder<'a> {
    queue: &'a ProtocolObject<dyn MTLCommandQueue>,
    open: RefCell<Recording>,
    /// Labelled stage times when profiling, or the first error met while collecting them.
    stages: Option<RefCell<Result<Stages>>>,
}

fn size([width, height, depth]: [usize; 3]) -> MTLSize {
    MTLSize { width, height, depth }
}

impl Encoder<'_> {
    fn raw(&self) -> Ref<'_, ProtocolObject<dyn MTLComputeCommandEncoder>> {
        Ref::map(self.open.borrow(), |open| &*open.encoder)
    }

    /// Makes later dispatches wait for all earlier ones; `label` names the work before it.
    pub fn barrier(&self, label: &'static str) {
        let Some(stages) = &self.stages else {
            self.raw().memoryBarrierWithScope(MTLBarrierScope::Buffers);
            return;
        };
        let mut stages = stages.borrow_mut();
        let Ok(list) = stages.as_mut() else { return };
        let stage =
            Recording::open(self.queue).and_then(|next| self.open.replace(next).submit().wait());
        match stage {
            Ok(seconds) => list.push((label, seconds)),
            Err(error) => *stages = Err(error),
        }
    }

    /// Binds a pipeline, buffers from index 0 and `args` as inline bytes right after them.
    pub fn bind<A: Copy>(&self, pipeline: &Pipeline, buffers: &[Slice], args: A) -> &Self {
        let raw = self.raw();
        raw.setComputePipelineState(&pipeline.0);
        for (i, slice) in buffers.iter().enumerate() {
            // SAFETY: the offset was checked against the buffer length in `Buffer::at`.
            unsafe { raw.setBuffer_offset_atIndex(Some(&slice.buffer.raw), slice.offset, i) };
        }
        if size_of::<A>() > 0 {
            // SAFETY: Metal copies the bytes of `args` during the call.
            unsafe {
                raw.setBytes_length_atIndex(
                    NonNull::from(&args).cast(),
                    size_of::<A>(),
                    buffers.len(),
                );
            }
        }
        self
    }

    /// Binds one more buffer after the inline arguments.
    pub fn also(&self, index: usize, slice: Slice) -> &Self {
        // SAFETY: as in `bind`.
        unsafe {
            self.raw().setBuffer_offset_atIndex(Some(&slice.buffer.raw), slice.offset, index)
        };
        self
    }

    pub fn threads(&self, grid: [usize; 3], group: [usize; 3]) {
        self.raw().dispatchThreads_threadsPerThreadgroup(size(grid), size(group));
    }

    pub fn groups(&self, grid: [usize; 3], threads: usize) {
        let group = size([threads, 1, 1]);
        self.raw().dispatchThreadgroups_threadsPerThreadgroup(size(grid), group);
    }

    pub fn groups_indirect(&self, arguments: Slice, threads: usize) {
        // SAFETY: the bound buffer holds the threadgroup counts written by an earlier dispatch.
        unsafe {
            self.raw()
                .dispatchThreadgroupsWithIndirectBuffer_indirectBufferOffset_threadsPerThreadgroup(
                    &arguments.buffer.raw,
                    arguments.offset,
                    size([threads, 1, 1]),
                );
        }
    }
}
