//! Work splitting for the `parallel` feature.
//!
//! The heavy layers split their output rows (conv output channels, dense
//! output neurons) into one contiguous chunk per thread and run the usual
//! single-threaded kernel on each chunk, on a rayon pool owned by this
//! crate. Without the feature, or for work too small to be worth waking
//! other threads, the kernel runs once over everything on the calling
//! thread.

/// Below this many multiply-adds (about 16M), a split costs more than it
/// saves: on the benchmark desktop, splitting mid-sized convs and 1024x1024
/// matvecs made AlexNetLite, SqueezeNetLite and GatedMLP slower, while
/// ResNet18Cifar's large convs gained about 30%.
#[cfg(feature = "parallel")]
const MIN_PARALLEL_WORK: usize = 1 << 24;

/// Threads used when `RAYON_NUM_THREADS` isn't set. Measured on a 6-core /
/// 12-thread desktop, 4 threads beat both fewer and more (12 was slower than
/// one thread), and the Raspberry Pis have 4 cores.
#[cfg(feature = "parallel")]
const DEFAULT_MAX_THREADS: usize = 4;

/// The crate's thread pool: `RAYON_NUM_THREADS` threads if set, else
/// `min(available CPUs, DEFAULT_MAX_THREADS)`. Separate from rayon's global
/// pool so an application's own rayon use keeps its own sizing.
#[cfg(feature = "parallel")]
fn pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let from_env = std::env::var("RAYON_NUM_THREADS").ok().and_then(|v| v.parse::<usize>().ok());
        let available = std::thread::available_parallelism().map_or(1, |n| n.get());
        let threads = from_env.unwrap_or_else(|| available.min(DEFAULT_MAX_THREADS)).max(1);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("ml_runner-{i}"))
            .build()
            .expect("failed to start the ml_runner thread pool")
    })
}

/// Calls `kernel(first_row, out_chunk)` over `out` (`rows` rows of
/// `out.len() / rows` values each), split into contiguous row chunks run in
/// parallel when `work` (multiply-adds in total) is large enough.
pub(crate) fn for_row_chunks<F>(out: &mut [f32], rows: usize, work: usize, kernel: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    debug_assert!(rows > 0 && out.len().is_multiple_of(rows));

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        if work >= MIN_PARALLEL_WORK && rows >= 2 {
            let pool = pool();
            let threads = pool.current_num_threads();
            if threads > 1 {
                let row_len = out.len() / rows;
                let rows_per_chunk = rows.div_ceil(threads);
                pool.install(|| {
                    out.par_chunks_mut(rows_per_chunk * row_len)
                        .enumerate()
                        .for_each(|(i, chunk)| kernel(i * rows_per_chunk, chunk));
                });
                return;
            }
        }
    }

    let _ = work;
    kernel(0, out);
}
