//! Linux memory headroom without assuming that resident admission bytes are RSS.

#[derive(Clone, Copy)]
pub(super) struct HostMemory {
    pub(super) total: u64,
    pub(super) available: u64,
    pub(super) ceiling: u64,
    pub(super) room: u64,
}

#[cfg(target_os = "linux")]
pub(super) fn sample() -> Option<HostMemory> {
    use std::{fs, path::Path};
    let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
    let cgroups = fs::read_to_string("/proc/self/cgroup").ok()?;
    let mounts = fs::read_to_string("/proc/self/mountinfo").ok()?;
    read_memory(&meminfo, &cgroups, &mounts, |path| {
        fs::read_to_string(Path::new(path))
    })
}

#[cfg(not(target_os = "linux"))]
pub(super) fn sample() -> Option<HostMemory> {
    None
}

#[cfg(any(target_os = "linux", test))]
fn read_memory(
    meminfo: &str,
    cgroups: &str,
    mounts: &str,
    read: impl Fn(&str) -> std::io::Result<String>,
) -> Option<HostMemory> {
    let kib = |name: &str| {
        let mut fields = meminfo
            .lines()
            .find_map(|line| line.strip_prefix(name))?
            .split_whitespace();
        let n = fields.next()?.parse::<u64>().ok()?;
        (fields.next()? == "kB" && fields.next().is_none()).then_some(n.checked_mul(1024)?)
    };
    let total = kib("MemTotal:")?;
    let available = kib("MemAvailable:")?;
    if total == 0 || available > total {
        return None;
    }
    let mut sample = HostMemory {
        total,
        available,
        ceiling: total,
        room: available,
    };
    let mut membership = None;
    for line in cgroups.lines() {
        let mut parts = line.splitn(3, ':');
        let id = parts.next()?;
        let controllers = parts.next()?;
        let path = parts.next()?;
        if controllers
            .split(',')
            .any(|controller| controller == "memory")
        {
            // v1 and hybrid memory accounting are not interchangeable with v2.
            return None;
        }
        if id == "0" && controllers.is_empty() && membership.replace(path).is_some() {
            return None;
        }
    }
    let member = membership?;
    // Only advise when the real v2 root is visible. A delegated or namespace
    // root can hide stricter ancestors even if the mount says its root is `/`.
    const ROOT: &str = "/sys/fs/cgroup";
    let full_root = mounts.lines().any(|line| {
        let Some((left, right)) = line.split_once(" - ") else {
            return false;
        };
        let mut fields = left.split_whitespace().skip(3);
        fields.next() == Some("/")
            && fields.next() == Some(ROOT)
            && right.split_whitespace().next() == Some("cgroup2")
    });
    if !full_root
        || !read(&format!("{ROOT}/cgroup.controllers"))
            .ok()?
            .split_whitespace()
            .any(|c| c == "memory")
        || !matches!(read(&format!("{ROOT}/memory.max")), Err(error) if error.kind() == std::io::ErrorKind::NotFound)
    {
        return None;
    }
    let member = member.strip_prefix('/')?;
    let mut path = ROOT.to_owned();
    for component in member.split('/').filter(|component| !component.is_empty()) {
        if matches!(component, "." | "..") {
            return None;
        }
        path.push('/');
        path.push_str(component);
        let limit = |key| -> Option<Option<u64>> {
            match read(&format!("{path}/{key}")) {
                Ok(value) if value.trim() == "max" => Some(None),
                Ok(value) => Some(Some(value.trim().parse().ok()?)),
                // A missing ancestor controller file is ambiguous. Do not give
                // a limit on systems where the complete hierarchy can't be read.
                Err(_) => None,
            }
        };
        let max = limit("memory.max")?;
        let high = limit("memory.high")?;
        if let Some(limit) = max.into_iter().chain(high).min() {
            let used = read(&format!("{path}/memory.current"))
                .ok()?
                .trim()
                .parse::<u64>()
                .ok()?;
            sample.ceiling = sample.ceiling.min(limit);
            sample.room = sample.room.min(limit.saturating_sub(used));
        }
    }
    Some(sample)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Error, ErrorKind};

    const MEM: &str = "MemTotal: 20000 kB\nMemAvailable: 16000 kB\n";
    const MOUNT: &str = "37 29 0:35 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw";

    #[test]
    fn finite_ancestor_and_child_pressure_bound_available_host_ram() {
        let sample = read_memory(MEM, "0::/parent/child", MOUNT, |path| {
            let value = match path.strip_prefix("/sys/fs/cgroup/").unwrap() {
                "cgroup.controllers" => "cpu memory io",
                "parent/memory.max" => "4000000",
                "parent/memory.current" => "3500000",
                "parent/child/memory.high" => "3000000",
                "parent/child/memory.current" => "2900000",
                "parent/memory.high" | "parent/child/memory.max" => "max",
                _ => return Err(Error::from(ErrorKind::NotFound)),
            };
            Ok(value.into())
        })
        .unwrap();
        assert_eq!(sample.room, 100_000);
        assert_eq!(sample.ceiling, 3_000_000);
        assert_eq!(sample.available, 16_000 * 1024);
    }

    #[test]
    fn declines_hidden_or_unreadable_limits() {
        let read = |path: &str| {
            if path.ends_with("cgroup.controllers") {
                Ok("memory".into())
            } else if path == "/sys/fs/cgroup/memory.max" {
                Err(Error::from(ErrorKind::NotFound))
            } else {
                Err(Error::from(ErrorKind::PermissionDenied))
            }
        };
        assert!(read_memory(MEM, "0::/leaf", MOUNT, read).is_none());
        assert!(read_memory(MEM, "2:memory:/leaf", MOUNT, read).is_none());
        assert!(read_memory(MEM, "0::/", &MOUNT.replacen(" / ", " /hidden ", 1), read).is_none());
        assert!(read_memory(MEM, "0::/", MOUNT, |_| Ok("memory".into())).is_none());
        assert!(read_memory(MEM, "0::/", MOUNT, read).is_some());
    }
}
