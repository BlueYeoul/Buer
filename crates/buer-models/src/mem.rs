//! macOS memory figures: system-wide availability and per-process footprint.

use std::ffi::c_void;

#[repr(C)]
#[derive(Default)]
struct VmStatistics64 {
    free_count: u32,
    active_count: u32,
    inactive_count: u32,
    wire_count: u32,
    zero_fill_count: u64,
    reactivations: u64,
    pageins: u64,
    pageouts: u64,
    faults: u64,
    cow_faults: u64,
    lookups: u64,
    hits: u64,
    purges: u64,
    purgeable_count: u32,
    speculative_count: u32,
    decompressions: u64,
    compressions: u64,
    swapins: u64,
    swapouts: u64,
    compressor_page_count: u32,
    throttled_count: u32,
    external_page_count: u32,
    internal_page_count: u32,
    total_uncompressed_pages_in_compressor: u64,
}

/// rusage_info_v2 (only the fields up to ri_phys_footprint matter here).
#[repr(C)]
struct RusageInfoV2 {
    uuid: [u8; 16],
    user_time: u64,
    system_time: u64,
    pkg_idle_wkups: u64,
    interrupt_wkups: u64,
    pageins: u64,
    wired_size: u64,
    resident_size: u64,
    phys_footprint: u64,
    proc_start_abstime: u64,
    proc_exit_abstime: u64,
    child_user_time: u64,
    child_system_time: u64,
    child_pkg_idle_wkups: u64,
    child_interrupt_wkups: u64,
    child_pageins: u64,
    child_elapsed_abstime: u64,
    diskio_bytesread: u64,
    diskio_byteswritten: u64,
}

extern "C" {
    fn mach_host_self() -> u32;
    fn host_statistics64(host: u32, flavor: i32, info: *mut i32, count: *mut u32) -> i32;
    fn host_page_size(host: u32, size: *mut usize) -> i32;
    fn sysctl(name: *mut i32, namelen: u32, oldp: *mut c_void, oldlenp: *mut usize, newp: *mut c_void, newlen: usize) -> i32;
    fn sysctlbyname(name: *const i8, oldp: *mut c_void, oldlenp: *mut usize, newp: *mut c_void, newlen: usize) -> i32;
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut c_void) -> i32;
    fn getpid() -> i32;
    fn proc_pidinfo(pid: i32, flavor: i32, arg: u64, buffer: *mut c_void, size: i32) -> i32;
}

const HOST_VM_INFO64: i32 = 4;
const RUSAGE_INFO_V2: i32 = 2;
pub const MB: u64 = 1024 * 1024;

pub fn physical_bytes() -> u64 {
    let mut v: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let name = c"hw.memsize";
    // SAFETY: v and len are valid; no new value is set.
    let ok = unsafe { sysctlbyname(name.as_ptr(), &mut v as *mut u64 as *mut c_void, &mut len, std::ptr::null_mut(), 0) } == 0;
    if ok { v } else { 16 * 1024 * MB }
}

/// Memory that new allocations can get without paging anonymous memory out: total minus
/// app memory (internal - purgeable), wired and compressed pages. File cache counts as available.
pub fn available_bytes() -> u64 {
    let mut s = VmStatistics64::default();
    let mut count = (std::mem::size_of::<VmStatistics64>() / 4) as u32;
    let mut page: usize = 16384;
    // SAFETY: s is a properly sized, writable vm_statistics64 buffer.
    let ok = unsafe {
        let h = mach_host_self();
        host_page_size(h, &mut page);
        host_statistics64(h, HOST_VM_INFO64, &mut s as *mut _ as *mut i32, &mut count) == 0
    };
    if !ok {
        return physical_bytes() / 2;
    }
    let p = page as u64;
    let used = (s.internal_page_count as u64).saturating_sub(s.purgeable_count as u64) + s.wire_count as u64 + s.compressor_page_count as u64;
    physical_bytes().saturating_sub(used * p)
}

/// A process's physical footprint (what Activity Monitor calls Memory), if it exists.
pub fn footprint(pid: i32) -> Option<u64> {
    let mut info = std::mem::MaybeUninit::<RusageInfoV2>::zeroed();
    // SAFETY: the buffer is large enough for RUSAGE_INFO_V2.
    let rc = unsafe { proc_pid_rusage(pid, RUSAGE_INFO_V2, info.as_mut_ptr() as *mut c_void) };
    (rc == 0).then(|| unsafe { info.assume_init() }.phys_footprint)
}

/// Memory a model process occupies: the larger of its footprint and its resident size.
/// Footprint misses weights mapped from files (Core AI models, mmap'd GGUF/FP8 weights);
/// resident size misses compressed memory. Either alone under-counts some servers.
pub fn usage(pid: i32) -> Option<u64> {
    let mut info = std::mem::MaybeUninit::<RusageInfoV2>::zeroed();
    // SAFETY: the buffer is large enough for RUSAGE_INFO_V2.
    let rc = unsafe { proc_pid_rusage(pid, RUSAGE_INFO_V2, info.as_mut_ptr() as *mut c_void) };
    (rc == 0 && pid_alive(pid)).then(|| {
        let i = unsafe { info.assume_init() };
        i.phys_footprint.max(i.resident_size)
    })
}

pub fn self_footprint() -> u64 {
    footprint(unsafe { getpid() }).unwrap_or(0)
}

/// Running (not exited, and not a zombie waiting to be reaped).
pub fn pid_alive(pid: i32) -> bool {
    const PROC_PIDTBSDINFO: i32 = 3;
    let mut buf = [0u8; 136]; // struct proc_bsdinfo
    // SAFETY: buf is the size of proc_bsdinfo. Zombies make this call fail.
    unsafe { proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, buf.as_mut_ptr() as *mut c_void, buf.len() as i32) == buf.len() as i32 }
}

/// A process's exact argv (arguments with spaces intact).
pub fn proc_args(pid: i32) -> Option<Vec<String>> {
    const CTL_KERN: i32 = 1;
    const KERN_PROCARGS2: i32 = 49;
    let mut mib = [CTL_KERN, KERN_PROCARGS2, pid];
    let mut len: usize = 0;
    // SAFETY: size query, then a buffer of that size.
    unsafe {
        if sysctl(mib.as_mut_ptr(), 3, std::ptr::null_mut(), &mut len, std::ptr::null_mut(), 0) != 0 {
            return None;
        }
    }
    let mut buf = vec![0u8; len];
    unsafe {
        if sysctl(mib.as_mut_ptr(), 3, buf.as_mut_ptr() as *mut c_void, &mut len, std::ptr::null_mut(), 0) != 0 {
            return None;
        }
    }
    buf.truncate(len);
    let argc = i32::from_ne_bytes(buf.get(..4)?.try_into().ok()?) as usize;
    // argc, the executable path, NUL padding, then argv[0..argc].
    let mut rest = &buf[4..];
    let end = rest.iter().position(|b| *b == 0)?;
    rest = &rest[end..];
    let start = rest.iter().position(|b| *b != 0)?;
    rest = &rest[start..];
    let args: Vec<String> = rest.split(|b| *b == 0).take(argc).map(|a| String::from_utf8_lossy(a).into_owned()).collect();
    (args.len() == argc).then_some(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn figures_are_plausible() {
        let total = physical_bytes();
        assert!(total >= 4 * 1024 * MB);
        let avail = available_bytes();
        assert!(avail > 0 && avail <= total, "{avail} of {total}");
        let before = self_footprint();
        let mut v = vec![1u8; 256 * MB as usize];
        for i in (0..v.len()).step_by(16384) {
            v[i] = i as u8;
        }
        std::hint::black_box(&mut v);
        let after = self_footprint();
        assert!(after >= before + 200 * MB, "footprint {before} -> {after}");
        drop(v);
        assert!(!pid_alive(999_999));
        assert!(pid_alive(unsafe { getpid() }));
        let mut z = std::process::Command::new("true").spawn().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(!pid_alive(z.id() as i32), "a zombie is not alive");
        z.wait().unwrap();
        let mut c = std::process::Command::new("/bin/sh").args(["-c", "sleep 5; true", "with space"]).spawn().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert_eq!(proc_args(c.id() as i32).unwrap(), ["/bin/sh", "-c", "sleep 5; true", "with space"]);
        c.kill().unwrap();
        c.wait().unwrap();
    }
}
