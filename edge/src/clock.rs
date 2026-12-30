//! The speaker's kernel predates the 64-bit time calls. The C library tries one
//! before every clock read, and the kernel logs each failure, which pushes
//! everything else out of the system log within minutes. Ask for the old call
//! directly. build.rs routes the C library's function here.

const SYS_CLOCK_GETTIME: i32 = 263;

#[repr(C)]
struct Old {
    seconds: i32,
    nanos: i32,
}
/// `struct timespec` of the C library on little-endian 32-bit ARM.
#[repr(C)]
pub struct Timespec {
    seconds: i64,
    nanos: i32,
    padding: i32,
}
extern "C" {
    fn syscall(number: i32, ...) -> i32;
}

#[no_mangle]
pub unsafe extern "C" fn __wrap___clock_gettime64(clock: i32, time: *mut Timespec) -> i32 {
    let mut old = Old {
        seconds: 0,
        nanos: 0,
    };
    let result = syscall(SYS_CLOCK_GETTIME, clock, &mut old as *mut Old);
    if result == 0 {
        time.write(Timespec {
            seconds: old.seconds.into(),
            nanos: old.nanos,
            padding: 0,
        });
    }
    result
}
