//! Minimal hand-written binding to libpipewire-0.3, loaded at run time.
//! Only stable, exported C functions are used; the single SPA format pod is
//! embedded as words produced by `spa_format_audio_raw_build` from the real
//! 1.6 headers (F32, 48 kHz, mono).

#![allow(non_camel_case_types, clippy::type_complexity)]

use std::ffi::{c_char, c_int, c_void};
use std::sync::OnceLock;

pub enum pw_thread_loop {}
pub enum pw_loop {}
pub enum pw_stream {}
pub enum pw_properties {}

#[repr(C)]
pub struct spa_chunk {
    pub offset: u32,
    pub size: u32,
    pub stride: i32,
    pub flags: i32,
}

#[repr(C)]
pub struct spa_data {
    pub type_: u32,
    pub flags: u32,
    pub fd: i64,
    pub mapoffset: u32,
    pub maxsize: u32,
    pub data: *mut c_void,
    pub chunk: *mut spa_chunk,
}

#[repr(C)]
pub struct spa_buffer {
    pub n_metas: u32,
    pub n_datas: u32,
    pub metas: *mut c_void,
    pub datas: *mut spa_data,
}

#[repr(C)]
pub struct pw_buffer {
    pub buffer: *mut spa_buffer,
    pub user_data: *mut c_void,
    pub size: u64,
    pub requested: u64,
    pub time: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct pw_time {
    pub now: i64,
    pub rate_num: u32,
    pub rate_denom: u32,
    pub ticks: u64,
    pub delay: i64,
    pub queued: u64,
    pub buffered: u64,
    pub queued_buffers: u32,
    pub avail_buffers: u32,
    pub size: u64,
}

type Cb = Option<unsafe extern "C" fn(*mut c_void)>;

#[repr(C)]
pub struct pw_stream_events {
    pub version: u32,
    pub destroy: Cb,
    pub state_changed: Option<unsafe extern "C" fn(*mut c_void, c_int, c_int, *const c_char)>,
    pub control_info: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void)>,
    pub io_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *mut c_void, u32)>,
    pub param_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void)>,
    pub add_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut pw_buffer)>,
    pub remove_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut pw_buffer)>,
    pub process: Cb,
    pub drained: Cb,
    pub command: Option<unsafe extern "C" fn(*mut c_void, *const c_void)>,
    pub trigger_done: Cb,
}

pub const PW_VERSION_STREAM_EVENTS: u32 = 2;
pub const PW_ID_ANY: u32 = 0xffff_ffff;
pub const SPA_DIRECTION_INPUT: u32 = 0;
pub const SPA_DIRECTION_OUTPUT: u32 = 1;
pub const PW_STREAM_FLAG_AUTOCONNECT: u32 = 1 << 0;
pub const PW_STREAM_FLAG_MAP_BUFFERS: u32 = 1 << 2;
pub const PW_STREAM_FLAG_RT_PROCESS: u32 = 1 << 4;
/// Not scheduled by the graph: runs when `pw_stream_trigger_process` is
/// called (here: from the capture callback, right after the DSP).
pub const PW_STREAM_FLAG_TRIGGER: u32 = 1 << 9;
pub const PW_STREAM_STATE_ERROR: c_int = -1;
pub const PW_STREAM_STATE_STREAMING: c_int = 3;

/// EnumFormat pod: audio/raw, F32LE, rate 48000, channels 1, position [MONO].
pub static FORMAT_POD: [u32; 42] = [
    160, 15, 262147, 3, 1, 0, 4, 3, 1, 0, 2, 0, 4, 3, 1, 0, 65537, 0, 4, 3, 283, 0, 65539, 0, 4, 4,
    48000, 0, 65540, 0, 4, 4, 1, 0, 65541, 0, 12, 13, 4, 3, 2, 0,
];

pub struct Lib {
    _lib: libloading::Library,
    pub pw_init: unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char),
    pub pw_thread_loop_new:
        unsafe extern "C" fn(*const c_char, *const c_void) -> *mut pw_thread_loop,
    pub pw_thread_loop_get_loop: unsafe extern "C" fn(*mut pw_thread_loop) -> *mut pw_loop,
    pub pw_thread_loop_start: unsafe extern "C" fn(*mut pw_thread_loop) -> c_int,
    pub pw_thread_loop_stop: unsafe extern "C" fn(*mut pw_thread_loop),
    pub pw_thread_loop_destroy: unsafe extern "C" fn(*mut pw_thread_loop),
    pub pw_thread_loop_lock: unsafe extern "C" fn(*mut pw_thread_loop),
    pub pw_thread_loop_unlock: unsafe extern "C" fn(*mut pw_thread_loop),
    pub pw_properties_new_string: unsafe extern "C" fn(*const c_char) -> *mut pw_properties,
    pub pw_stream_new_simple: unsafe extern "C" fn(
        *mut pw_loop,
        *const c_char,
        *mut pw_properties,
        *const pw_stream_events,
        *mut c_void,
    ) -> *mut pw_stream,
    pub pw_stream_connect:
        unsafe extern "C" fn(*mut pw_stream, u32, u32, u32, *mut *const c_void, u32) -> c_int,
    pub pw_stream_destroy: unsafe extern "C" fn(*mut pw_stream),
    pub pw_stream_dequeue_buffer: unsafe extern "C" fn(*mut pw_stream) -> *mut pw_buffer,
    pub pw_stream_queue_buffer: unsafe extern "C" fn(*mut pw_stream, *mut pw_buffer) -> c_int,
    pub pw_stream_get_time_n: unsafe extern "C" fn(*mut pw_stream, *mut pw_time, usize) -> c_int,
    pub pw_stream_get_node_id: unsafe extern "C" fn(*mut pw_stream) -> u32,
    pub pw_stream_trigger_process: unsafe extern "C" fn(*mut pw_stream) -> c_int,
}

static LIB: OnceLock<Result<Lib, String>> = OnceLock::new();

/// Load libpipewire once and call `pw_init`.
pub fn lib() -> Result<&'static Lib, String> {
    LIB.get_or_init(|| unsafe { load() })
        .as_ref()
        .map_err(Clone::clone)
}

unsafe fn load() -> Result<Lib, String> {
    let l = unsafe { libloading::Library::new("libpipewire-0.3.so.0") }
        .map_err(|e| format!("cannot load libpipewire-0.3.so.0: {e}"))?;
    macro_rules! sym {
        ($name:ident) => {
            *unsafe { l.get(concat!(stringify!($name), "\0").as_bytes()) }
                .map_err(|e| format!("libpipewire: {}: {e}", stringify!($name)))?
        };
    }
    let lib = Lib {
        pw_init: sym!(pw_init),
        pw_thread_loop_new: sym!(pw_thread_loop_new),
        pw_thread_loop_get_loop: sym!(pw_thread_loop_get_loop),
        pw_thread_loop_start: sym!(pw_thread_loop_start),
        pw_thread_loop_stop: sym!(pw_thread_loop_stop),
        pw_thread_loop_destroy: sym!(pw_thread_loop_destroy),
        pw_thread_loop_lock: sym!(pw_thread_loop_lock),
        pw_thread_loop_unlock: sym!(pw_thread_loop_unlock),
        pw_properties_new_string: sym!(pw_properties_new_string),
        pw_stream_new_simple: sym!(pw_stream_new_simple),
        pw_stream_connect: sym!(pw_stream_connect),
        pw_stream_destroy: sym!(pw_stream_destroy),
        pw_stream_dequeue_buffer: sym!(pw_stream_dequeue_buffer),
        pw_stream_queue_buffer: sym!(pw_stream_queue_buffer),
        pw_stream_get_time_n: sym!(pw_stream_get_time_n),
        pw_stream_get_node_id: sym!(pw_stream_get_node_id),
        pw_stream_trigger_process: sym!(pw_stream_trigger_process),
        _lib: l,
    };
    unsafe { (lib.pw_init)(std::ptr::null_mut(), std::ptr::null_mut()) };
    Ok(lib)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_match_the_c_headers() {
        // sizes printed by a C probe compiled against pipewire 1.6 headers
        assert_eq!(std::mem::size_of::<pw_time>(), 64);
        assert_eq!(std::mem::size_of::<spa_data>(), 40);
        assert_eq!(std::mem::size_of::<spa_buffer>(), 24);
        assert_eq!(std::mem::size_of::<spa_chunk>(), 16);
        assert_eq!(std::mem::size_of::<pw_stream_events>(), 8 + 11 * 8);
        // pod header: body size + 8 == total bytes
        assert_eq!(FORMAT_POD[0] as usize + 8, FORMAT_POD.len() * 4);
    }
}
