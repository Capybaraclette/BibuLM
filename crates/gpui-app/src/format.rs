//! Formatting helpers ported 1:1 from `ui/src/api.ts`.

use bibulm_core::{BufferAllocation, MemoryComponentBreakdown, MemoryPlacementReport};

/// GPU vs CPU totals (in MiB) for model weights, KV cache, and compute buffers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacementTotals {
    pub gpu_model: f64,
    pub cpu_model: f64,
    pub gpu_kv: f64,
    pub cpu_kv: f64,
    pub gpu_compute: f64,
    pub cpu_compute: f64,
    pub total_gpu: f64,
    pub total_cpu: f64,
}

/// Binary size units, matching `formatBytes` in `api.ts`.
const SIZE_UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];

/// Format a byte count with binary units (`0 B`, `1.50 KB`, `100 MB`, ...).
pub fn format_bytes(bytes: u64) -> String {
    if bytes == 0 {
        return "0 B".to_string();
    }
    let idx = ((bytes as f64).log(1024.0).floor() as usize).min(SIZE_UNITS.len() - 1);
    let val = bytes as f64 / 1024f64.powi(idx as i32);
    if val >= 100.0 {
        format!("{val:.0} {}", SIZE_UNITS[idx])
    } else {
        format!("{val:.2} {}", SIZE_UNITS[idx])
    }
}

/// Format a MiB amount, promoting to GB above 1024 (`formatMiB` in `api.ts`).
pub fn format_mib(mib: f64) -> String {
    if !mib.is_finite() || mib <= 0.0 {
        return "0 MiB".to_string();
    }
    if mib >= 1024.0 {
        format!("{:.2} GB", mib / 1024.0)
    } else {
        format!("{:.0} MiB", mib)
    }
}

/// Format a transfer speed, matching the UI's `formatBytes(x)/s` convention
/// (used e.g. in `DownloadsPopover`).
pub fn format_speed(bytes_per_sec: f64) -> String {
    if !bytes_per_sec.is_finite() || bytes_per_sec <= 0.0 {
        return "0 B/s".to_string();
    }
    format!("{}/s", format_bytes(bytes_per_sec as u64))
}

/// Format remaining time (`formatEta` in `api.ts`).
pub fn format_eta(secs: Option<u64>) -> String {
    let Some(secs) = secs else {
        return "—".to_string();
    };
    if secs < 60 {
        return format!("{secs}s");
    }
    let m = secs / 60;
    let s = secs % 60;
    if m < 60 {
        return format!("{m}m {s}s");
    }
    let h = m / 60;
    format!("{h}h {}m", m % 60)
}

/// Sum GPU/CPU totals from a component breakdown (`breakdownTotals`).
pub fn breakdown_totals(b: &MemoryComponentBreakdown) -> PlacementTotals {
    let gpu_model = b.dense_vram_mib
        + b.moe_experts_vram_mib
        + b.mtp_vram_mib
        + b.ple_vram_mib
        + b.vision_vram_mib;
    let cpu_model =
        b.dense_ram_mib + b.moe_experts_ram_mib + b.mtp_ram_mib + b.ple_ram_mib + b.vision_ram_mib;
    PlacementTotals {
        gpu_model,
        cpu_model,
        gpu_kv: b.kv_cache_vram_mib,
        cpu_kv: b.kv_cache_ram_mib,
        gpu_compute: b.compute_vram_mib,
        cpu_compute: b.compute_ram_mib,
        total_gpu: gpu_model + b.kv_cache_vram_mib + b.compute_vram_mib,
        total_cpu: cpu_model + b.kv_cache_ram_mib + b.compute_ram_mib,
    }
}

/// Resolve GPU/CPU totals from a placement report (`placementTotals`):
/// prefer the supplied breakdown, fall back to summed buffers, then to the
/// report's estimated breakdown, and finally to live process memory.
pub fn placement_totals(
    p: &MemoryPlacementReport,
    breakdown: Option<&MemoryComponentBreakdown>,
) -> PlacementTotals {
    if let Some(b) = breakdown {
        let bt = breakdown_totals(b);
        if bt.total_gpu > 0.0 || bt.total_cpu > 0.0 {
            return bt;
        }
    }

    let gpu_model = sum_buffers(&p.model_buffers, true)
        + sum_buffers(&p.vision_buffers, true)
        + sum_buffers(&p.mtp_buffers, true);
    let cpu_model = sum_buffers(&p.model_buffers, false)
        + sum_buffers(&p.vision_buffers, false)
        + sum_buffers(&p.mtp_buffers, false);
    let gpu_kv = sum_buffers(&p.kv_buffers, true);
    let cpu_kv = sum_buffers(&p.kv_buffers, false);
    let gpu_compute = sum_buffers(&p.compute_buffers, true);
    let cpu_compute = sum_buffers(&p.compute_buffers, false);
    let total_gpu = gpu_model + gpu_kv + gpu_compute;
    let total_cpu = cpu_model + cpu_kv + cpu_compute;
    if total_gpu > 0.0 || total_cpu > 0.0 {
        return PlacementTotals {
            gpu_model,
            cpu_model,
            gpu_kv,
            cpu_kv,
            gpu_compute,
            cpu_compute,
            total_gpu,
            total_cpu,
        };
    }

    if let Some(est) = &p.estimated_breakdown {
        return breakdown_totals(est);
    }

    PlacementTotals {
        gpu_model: p.process_vram_mib.unwrap_or(0.0),
        cpu_model: p.process_ram_mib.unwrap_or(0.0),
        gpu_kv: 0.0,
        cpu_kv: 0.0,
        gpu_compute: 0.0,
        cpu_compute: 0.0,
        total_gpu: p.process_vram_mib.unwrap_or(0.0),
        total_cpu: p.process_ram_mib.unwrap_or(0.0),
    }
}

fn sum_buffers(buffers: &[BufferAllocation], gpu: bool) -> f64 {
    buffers
        .iter()
        .filter(|b| b.is_gpu == gpu)
        .map(|b| b.size_mib)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_bytes_matches_ui_units_and_precision() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(99), "99.00 B");
        assert_eq!(format_bytes(100), "100 B");
        assert_eq!(format_bytes(1023), "1023 B");
        assert_eq!(format_bytes(1024), "1.00 KB");
        assert_eq!(format_bytes(1536), "1.50 KB");
        assert_eq!(format_bytes(1024 * 1024), "1.00 MB");
        assert_eq!(format_bytes(100 * 1024 * 1024), "100 MB");
        assert_eq!(format_bytes(5 * 1024 * 1024 * 1024 * 1024), "5.00 TB");
        // Values above TB clamp to the TB unit.
        assert_eq!(
            format_bytes(2 * 1024 * 1024 * 1024 * 1024 * 1024),
            "2048 TB"
        );
    }

    #[test]
    fn format_mib_promotes_to_gb() {
        assert_eq!(format_mib(0.0), "0 MiB");
        assert_eq!(format_mib(-3.0), "0 MiB");
        assert_eq!(format_mib(f64::NAN), "0 MiB");
        assert_eq!(format_mib(512.0), "512 MiB");
        assert_eq!(format_mib(512.7), "513 MiB");
        assert_eq!(format_mib(1024.0), "1.00 GB");
        assert_eq!(format_mib(1536.0), "1.50 GB");
    }

    #[test]
    fn format_speed_appends_per_second() {
        assert_eq!(format_speed(0.0), "0 B/s");
        assert_eq!(format_speed(-1.0), "0 B/s");
        assert_eq!(format_speed(f64::NAN), "0 B/s");
        assert_eq!(format_speed(1024.0 * 1024.0), "1.00 MB/s");
        assert_eq!(format_speed(50.0 * 1024.0 * 1024.0), "50.00 MB/s");
    }

    #[test]
    fn format_eta_matches_ui_segments() {
        assert_eq!(format_eta(None), "—");
        assert_eq!(format_eta(Some(0)), "0s");
        assert_eq!(format_eta(Some(59)), "59s");
        assert_eq!(format_eta(Some(60)), "1m 0s");
        assert_eq!(format_eta(Some(3599)), "59m 59s");
        assert_eq!(format_eta(Some(3600)), "1h 0m");
        assert_eq!(format_eta(Some(7325)), "2h 2m");
    }
}
