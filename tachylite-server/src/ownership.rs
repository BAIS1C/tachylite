use std::io;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::ptr::null_mut;
use windows_sys::Win32::Foundation::{ERROR_INSUFFICIENT_BUFFER, HANDLE, NO_ERROR};
use windows_sys::Win32::NetworkManagement::IpHelper::{
    GetExtendedTcpTable, MIB_TCPROW_OWNER_PID, TCP_TABLE_OWNER_PID_LISTENER,
};
use windows_sys::Win32::Networking::WinSock::AF_INET;
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, IsProcessInJob, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
    SetInformationJobObject,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
};

pub(crate) struct RuntimeJob(&'static OwnedHandle);

impl RuntimeJob {
    pub(crate) fn contain_current_process() -> io::Result<Self> {
        // The handle is anonymous and non-inheritable. Assign the parent before spawning
        // anything, so even a backend grandchild created immediately inherits containment.
        let handle = unsafe { CreateJobObjectW(null_mut(), null_mut()) };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        let owner = unsafe { OwnedHandle::from_raw_handle(handle) };
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let limit_set = unsafe {
            SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                std::mem::size_of_val(&limits) as u32,
            )
        };
        if limit_set == 0 {
            return Err(io::Error::last_os_error());
        }
        if unsafe { AssignProcessToJobObject(handle, GetCurrentProcess()) } == 0 {
            return Err(io::Error::last_os_error());
        }
        // Closing the last handle would also terminate this process. Windows closes it
        // when this process exits or the adapter terminates it.
        Ok(Self(Box::leak(Box::new(owner))))
    }

    pub(crate) fn owns_listener(&self, port: u16) -> bool {
        let table = |buffer, size| unsafe {
            GetExtendedTcpTable(
                buffer,
                size,
                0,
                AF_INET as u32,
                TCP_TABLE_OWNER_PID_LISTENER,
                0,
            )
        };
        let mut size = 0_u32;
        if table(null_mut(), &mut size) != ERROR_INSUFFICIENT_BUFFER || size < 4 {
            return false;
        }
        let mut bytes = vec![0_u8; size as usize];
        if table(bytes.as_mut_ptr().cast(), &mut size) != NO_ERROR {
            return false;
        }
        let count = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as usize;
        bytes[4..]
            .chunks_exact(std::mem::size_of::<MIB_TCPROW_OWNER_PID>())
            .take(count)
            .any(|bytes| {
                let row = unsafe {
                    bytes
                        .as_ptr()
                        .cast::<MIB_TCPROW_OWNER_PID>()
                        .read_unaligned()
                };
                row.dwLocalAddr == u32::from_ne_bytes([127, 0, 0, 1])
                    && u16::from_be(row.dwLocalPort as u16) == port
                    && self.contains_process(row.dwOwningPid)
            })
    }

    fn contains_process(&self, pid: u32) -> bool {
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return false;
        }
        let owner = unsafe { OwnedHandle::from_raw_handle(handle) };
        let mut member = 0;
        let checked = unsafe {
            IsProcessInJob(
                owner.as_raw_handle() as HANDLE,
                self.0.as_raw_handle() as HANDLE,
                &mut member,
            )
        };
        checked != 0 && member != 0
    }
}
