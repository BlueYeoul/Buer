//! Safe wrapper over the Objective-C++ Metal runtime (src/metal/rt.mm).

use anyhow::{bail, Result};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};

extern "C" {
    fn bim_init(lib: *const c_void, len: usize, err: *mut c_char, errlen: usize) -> *mut c_void;
    fn bim_device_name(ctx: *mut c_void) -> *const c_char;
    fn bim_pipeline(ctx: *mut c_void, name: *const c_char, err: *mut c_char, errlen: usize) -> *mut c_void;
    fn bim_pipeline_max_threads(pipe: *mut c_void) -> u32;
    fn bim_buffer(ctx: *mut c_void, bytes: usize) -> *mut c_void;
    fn bim_buffer_wrap(ctx: *mut c_void, ptr: *mut c_void, bytes: usize) -> *mut c_void;
    fn bim_contents(buf: *mut c_void) -> *mut c_void;
    fn bim_buffer_free(buf: *mut c_void);
    fn bim_begin(ctx: *mut c_void);
    fn bim_dispatch(ctx: *mut c_void, pipe: *mut c_void, bufs: *const *mut c_void, offs: *const usize, nbuf: i32, bytes: *const c_void, nbytes: usize, bytes_index: i32, grid: *const u32, tg: *const u32, tgmem: u32);
    fn bim_commit_wait(ctx: *mut c_void, err: *mut c_char, errlen: usize) -> i32;
    fn bim_last_gpu_ms(ctx: *mut c_void) -> f64;
}

static METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.metallib"));

#[derive(Clone, Copy)]
pub struct Pipe {
    raw: *mut c_void,
    pub max_threads: u32,
}

/// A GPU buffer (shared memory). Freed on drop.
pub struct Buf {
    raw: *mut c_void,
    pub len: usize,
}

impl Buf {
    pub fn ptr<T>(&self) -> *mut T {
        unsafe { bim_contents(self.raw) as *mut T }
    }
    pub fn slice<T>(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr::<T>(), self.len / std::mem::size_of::<T>()) }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn slice_mut<T>(&self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr::<T>(), self.len / std::mem::size_of::<T>()) }
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        unsafe { bim_buffer_free(self.raw) }
    }
}

/// A buffer argument: the buffer and a byte offset into it.
#[derive(Clone, Copy)]
pub struct Arg<'a>(pub &'a Buf, pub usize);

impl<'a> From<&'a Buf> for Arg<'a> {
    fn from(b: &'a Buf) -> Self {
        Arg(b, 0)
    }
}

pub struct Gpu {
    ctx: *mut c_void,
    pipes: RefCell<HashMap<String, Pipe>>,
}

fn err_buf() -> Vec<c_char> {
    vec![0; 2048]
}
fn err_str(e: &[c_char]) -> String {
    unsafe { CStr::from_ptr(e.as_ptr()) }.to_string_lossy().into_owned()
}

impl Gpu {
    pub fn new() -> Result<Gpu> {
        let mut e = err_buf();
        let ctx = unsafe { bim_init(METALLIB.as_ptr() as *const c_void, METALLIB.len(), e.as_mut_ptr(), e.len()) };
        if ctx.is_null() {
            bail!("Metal: {}", err_str(&e));
        }
        Ok(Gpu { ctx, pipes: RefCell::default() })
    }

    pub fn name(&self) -> String {
        unsafe { CStr::from_ptr(bim_device_name(self.ctx)) }.to_string_lossy().into_owned()
    }

    pub fn pipe(&self, name: &str) -> Result<Pipe> {
        if let Some(p) = self.pipes.borrow().get(name) {
            return Ok(*p);
        }
        let mut e = err_buf();
        let c = CString::new(name)?;
        let raw = unsafe { bim_pipeline(self.ctx, c.as_ptr(), e.as_mut_ptr(), e.len()) };
        if raw.is_null() {
            bail!("pipeline {name}: {}", err_str(&e));
        }
        let p = Pipe { raw, max_threads: unsafe { bim_pipeline_max_threads(raw) } };
        self.pipes.borrow_mut().insert(name.to_string(), p);
        Ok(p)
    }

    pub fn buffer(&self, bytes: usize) -> Buf {
        let raw = unsafe { bim_buffer(self.ctx, bytes) };
        assert!(!raw.is_null(), "Metal buffer of {bytes} bytes");
        Buf { raw, len: bytes }
    }

    pub fn upload<T: Copy>(&self, data: &[T]) -> Buf {
        let b = self.buffer(std::mem::size_of_val(data));
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, b.ptr::<u8>(), b.len) };
        b
    }

    /// Wrap page-aligned memory (an mmap) without copying. The memory must outlive the buffer.
    pub unsafe fn wrap(&self, ptr: *mut u8, len: usize) -> Result<Buf> {
        let raw = bim_buffer_wrap(self.ctx, ptr as *mut c_void, len);
        if raw.is_null() {
            bail!("Metal could not map {len} bytes");
        }
        Ok(Buf { raw, len })
    }

    pub fn begin(&self) {
        unsafe { bim_begin(self.ctx) }
    }

    /// Commit, wait, and return the GPU time in ms.
    pub fn finish(&self) -> Result<f64> {
        let mut e = err_buf();
        if unsafe { bim_commit_wait(self.ctx, e.as_mut_ptr(), e.len()) } != 0 {
            bail!("GPU: {}", err_str(&e));
        }
        Ok(unsafe { bim_last_gpu_ms(self.ctx) })
    }

    /// Dispatch `grid` threadgroups of `tg` threads. Buffers go to indices 0.., the constant
    /// bytes (if any) to `bytes_index`.
    pub fn dispatch(&self, pipe: Pipe, args: &[Arg], bytes: &[u8], bytes_index: usize, grid: [u32; 3], tg: [u32; 3], tgmem: u32) {
        let raws: Vec<*mut c_void> = args.iter().map(|a| a.0.raw).collect();
        let offs: Vec<usize> = args.iter().map(|a| a.1).collect();
        unsafe {
            bim_dispatch(self.ctx, pipe.raw, raws.as_ptr(), offs.as_ptr(), args.len() as i32, bytes.as_ptr() as *const c_void, bytes.len(), bytes_index as i32, grid.as_ptr(), tg.as_ptr(), tgmem)
        }
    }
}

/// View a plain struct as bytes, for constant arguments.
pub fn bytes_of<T: Copy>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
}

pub fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    let r = 0x7FFF + ((b >> 16) & 1);
    ((b + r) >> 16) as u16
}
pub fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// This process's physical memory footprint in bytes (what Activity Monitor shows).
pub fn footprint() -> u64 {
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::proc_pid_rusage(std::process::id() as i32, libc::RUSAGE_INFO_V4, &mut info as *mut _ as *mut libc::rusage_info_t) };
    if rc == 0 { info.ri_phys_footprint } else { 0 }
}
