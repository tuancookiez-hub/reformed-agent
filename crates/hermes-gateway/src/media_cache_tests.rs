// SPDX-License-Identifier: MIT
// See LICENSE and NOTICE for copyright notices and Reformed Agent attribution.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::net::TcpListener;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::*;

fn cache_with_limits(
    dir: &Path,
    max_size: u64,
    ttl_seconds: u64,
    max_file_size: u64,
) -> MediaCache {
    MediaCache::new(&MediaCacheConfig {
        cache_dir: dir.to_string_lossy().into_owned(),
        max_size,
        ttl_seconds,
        max_file_size,
    })
    .expect("create media cache")
}

fn write_with_mtime(path: &Path, data: &[u8], modified: SystemTime) {
    std::fs::write(path, data).expect("write fixture file");
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .expect("open fixture file")
        .set_modified(modified)
        .expect("set fixture mtime");
}

fn tracker_snapshot(cache: &MediaCache) -> (bool, u64, u64, u64, u64) {
    let state = cache.size_tracker.state.lock_or_recover();
    (
        state.initialized,
        state.committed_bytes,
        state.in_flight_bytes,
        state.recount_epoch,
        state.cleanup_epoch,
    )
}

#[tokio::test]
async fn size_tracker_initializes_lazily_and_skips_rescans_under_cap() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let nested = tmp.path().join("documents/nested");
    std::fs::create_dir_all(&nested).expect("create nested dir");
    std::fs::write(nested.join("seed.pdf"), b"12345").expect("write seed");

    let cache = cache_with_limits(tmp.path(), 1024, 3600, 512);
    assert!(!cache.size_tracker.is_initialized());

    let first = cache
        .cache_document_from_bytes(b"abcdef", Some("first.pdf"))
        .await
        .expect("first write");
    assert!(first.path.is_file());

    let (init, committed, in_flight, recount_epoch, cleanup_epoch) = tracker_snapshot(&cache);
    assert!(init, "tracker should initialize on first capped write");
    assert_eq!(committed, 11);
    assert_eq!(in_flight, 0);
    assert_eq!(recount_epoch, 1);
    assert_eq!(cleanup_epoch, 0);

    for i in 0..20usize {
        cache
            .cache_document_from_bytes(b"0123456789", Some(&format!("doc-{i}.pdf")))
            .await
            .expect("under-cap write");
    }

    let (_, committed_after, in_flight_after, epoch_after, _) = tracker_snapshot(&cache);
    assert_eq!(committed_after, 211);
    assert_eq!(in_flight_after, 0);
    assert_eq!(
        epoch_after, 1,
        "under-cap writes must not trigger directory rescans"
    );
    assert_eq!(
        cache.calculate_cache_size().await.expect("disk size"),
        committed_after
    );
}

#[tokio::test]
async fn unlimited_cache_skips_init_on_writes_and_tracks_after_cleanup() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = cache_with_limits(tmp.path(), 0, 3600, 0);

    cache
        .cache_document_from_bytes(b"hello", Some("a.pdf"))
        .await
        .expect("unlimited write");
    assert!(
        !cache.size_tracker.is_initialized(),
        "unlimited cache should not walk disk on write"
    );

    let removed = cache.cleanup_expired(3600).await.expect("cleanup");
    assert_eq!(removed, 0);
    let (init, committed, in_flight, _, cleanup_epoch) = tracker_snapshot(&cache);
    assert!(init);
    assert_eq!(committed, 5);
    assert_eq!(in_flight, 0);
    assert_eq!(cleanup_epoch, 1);

    cache
        .cache_document_from_bytes(b"world!", Some("b.pdf"))
        .await
        .expect("second unlimited write");
    let (_, committed_after, _, _, _) = tracker_snapshot(&cache);
    assert_eq!(committed_after, 11);
}

#[tokio::test]
async fn cold_start_and_eviction_bursts_coalesce_concurrent_scans() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let docs = tmp.path().join("documents");
    std::fs::create_dir_all(&docs).expect("create docs");
    let expired_time = SystemTime::UNIX_EPOCH + Duration::from_secs(100);
    for i in 0..80usize {
        write_with_mtime(
            &docs.join(format!("old-{i:03}.pdf")),
            &[b'x'; 64],
            expired_time,
        );
    }
    for i in 0..20usize {
        std::fs::write(docs.join(format!("fresh-{i:03}.pdf")), [b'y'; 64]).expect("fresh file");
    }

    // 100 files * 64B = 6400B on disk; cap at 6400B so concurrent writes hit cold init + eviction.
    let cache = Arc::new(cache_with_limits(tmp.path(), 6400, 60, 1024));
    let mut handles = Vec::new();
    for i in 0..16usize {
        let cache = Arc::clone(&cache);
        handles.push(tokio::spawn(async move {
            cache
                .cache_document_from_bytes(&[b'z'; 512], Some(&format!("burst-{i}.pdf")))
                .await
        }));
    }

    let mut succeeded = 0usize;
    let mut failed = 0usize;
    for handle in handles {
        match handle.await.expect("join burst writer") {
            Ok(_) => succeeded += 1,
            Err(err) => {
                assert!(
                    err.to_string().contains("Cache size limit exceeded"),
                    "unexpected error: {err}"
                );
                failed += 1;
            }
        }
    }

    // 20 fresh files occupy 1280B; remaining capacity is 5120B = exactly 10 writes of 512B.
    assert_eq!(succeeded, 10, "expected 10 writes to fit after eviction");
    assert_eq!(failed, 6, "expected 6 writes to be rejected at capacity");

    let (init, committed, in_flight, recount_epoch, cleanup_epoch) = tracker_snapshot(&cache);
    assert!(init);
    assert_eq!(in_flight, 0);
    assert_eq!(committed, 6400);
    assert_eq!(cache.calculate_cache_size().await.expect("disk size"), 6400);
    assert!(
        cleanup_epoch <= 2,
        "concurrent eviction burst should coalesce scans (cleanup_epoch={cleanup_epoch}, recount_epoch={recount_epoch})"
    );
}

#[tokio::test]
async fn stale_high_and_stale_low_counters_self_heal_on_recount() {
    let tmp = tempfile::tempdir().expect("tempdir");
    // ttl_seconds = 0 exercises the recount-only slow path when capacity is reached.
    let cache = cache_with_limits(tmp.path(), 20, 0, 20);

    let first = cache
        .cache_document_from_bytes(b"0123456789", Some("a.pdf"))
        .await
        .expect("write a");
    let second = cache
        .cache_document_from_bytes(b"abcdefghij", Some("b.pdf"))
        .await
        .expect("write b");

    let full_err = cache
        .cache_document_from_bytes(b"x", Some("c.pdf"))
        .await
        .unwrap_err();
    assert!(full_err.to_string().contains("Cache size limit exceeded"));

    // External delete + external truncation make the cached counter stale-high (20 vs 3 on disk).
    std::fs::remove_file(&first.path).expect("external remove");
    std::fs::write(&second.path, b"abc").expect("external truncate");

    cache
        .cache_document_from_bytes(b"01234567890123456", Some("d.pdf"))
        .await
        .expect("stale-high counter must self-heal and accept 17B");
    let (_, committed, in_flight, _, _) = tracker_snapshot(&cache);
    assert_eq!(committed, 20);
    assert_eq!(in_flight, 0);

    // External file addition makes the cached counter stale-low until recount.
    let external = tmp.path().join("documents/external.pdf");
    std::fs::write(&external, b"1234567890").expect("external add");
    let over_err = cache
        .cache_document_from_bytes(b"z", Some("e.pdf"))
        .await
        .unwrap_err();
    assert!(
        over_err.to_string().contains("current=30"),
        "recount must detect external bytes: {over_err}"
    );
    let (_, healed_committed, _, _, _) = tracker_snapshot(&cache);
    assert_eq!(healed_committed, 30);
}

#[tokio::test]
async fn failed_writes_and_commit_errors_leak_zero_bytes() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = cache_with_limits(tmp.path(), 64, 1, 64);

    // 1. Subdirectory creation failure rolls back reservation.
    let blocked = tmp.path().join("documents");
    std::fs::write(&blocked, b"file").expect("block documents dir");
    let err = cache
        .cache_document_from_bytes(b"12345678", Some("a.pdf"))
        .await
        .unwrap_err();
    assert!(err
        .to_string()
        .contains("Failed to create cache subdirectory"));
    assert_eq!(tracker_snapshot(&cache).2, 0);
    std::fs::remove_file(&blocked).expect("unblock documents dir");

    // 2. File write failure (overlong name) rolls back reservation.
    let too_long = "x".repeat(4096);
    let err = cache
        .write_bytes_to_cache("audio", b"12345678", &too_long)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("Failed to create file"));
    assert_eq!(tracker_snapshot(&cache).2, 0);

    // 3. commit_downloaded_file replace failure (directory at dest) rolls back reservation.
    let dir_dest = tmp.path().join("images/dir-dest");
    std::fs::create_dir_all(&dir_dest).expect("create dir dest");
    let tmp_a = tmp.path().join("images/.a.part");
    std::fs::write(&tmp_a, b"data").expect("write tmp_a");
    let res = cache
        .size_tracker
        .try_reserve(4, 64)
        .expect("reserve for replace error");
    let replace_err = cache
        .commit_downloaded_file(TempFileGuard::new(tmp_a.clone()), &dir_dest, 4, Some(res))
        .await
        .unwrap_err();
    assert!(replace_err
        .to_string()
        .contains("Failed to replace existing cached file"));
    assert_eq!(tracker_snapshot(&cache).2, 0);
    let _ = std::fs::remove_file(&tmp_a);

    // 4. commit_downloaded_file rename failure removes dest bytes and rolls back reservation.
    let existing_dest = tmp.path().join("images/existing.bin");
    std::fs::write(&existing_dest, b"12345").expect("write existing dest");
    let stats = scan_dir_async(tmp.path().to_path_buf(), None, None)
        .await
        .expect("scan");
    cache.size_tracker.apply_scan(stats.remaining_bytes, false);
    assert_eq!(tracker_snapshot(&cache).1, 5);

    let missing_tmp = tmp.path().join("images/.missing.part");
    let res = cache
        .size_tracker
        .try_reserve(4, 64)
        .expect("reserve for rename error");
    let move_err = cache
        .commit_downloaded_file(
            TempFileGuard::new(missing_tmp),
            &existing_dest,
            4,
            Some(res),
        )
        .await
        .unwrap_err();
    assert!(move_err.to_string().contains("Failed to move cached file"));
    assert_eq!(tracker_snapshot(&cache).1, 0);
    assert_eq!(tracker_snapshot(&cache).2, 0);
}

#[tokio::test]
async fn dropped_download_releases_reservation_and_removes_part_file() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = cache_with_limits(tmp.path(), 64, 1, 64);

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let url = format!(
        "http://{}/stalled.bin",
        listener.local_addr().expect("addr")
    );
    let (sent_tx, sent_rx) = tokio::sync::oneshot::channel();
    let (hold_tx, hold_rx) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.expect("accept");
        let mut stream = BufReader::new(stream);
        let mut line = String::new();
        loop {
            line.clear();
            if stream.read_line(&mut line).await.expect("read req") == 0 || line == "\r\n" {
                break;
            }
        }
        stream
            .get_mut()
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 32\r\n\r\npartial-")
            .await
            .expect("write partial");
        stream.get_mut().flush().await.expect("flush partial");
        let _ = sent_tx.send(());
        let _ = hold_rx.await;
    });

    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("client");
    let req = client.get(&url);
    let mut download = Box::pin(cache.cache_file_from_request(&url, "images", "stalled.bin", req));
    let timed_out = tokio::select! {
        _ = &mut download => false,
        _ = async {
            let _ = sent_rx.await;
            tokio::time::sleep(Duration::from_millis(50)).await;
        } => true,
    };
    assert!(
        timed_out,
        "download should still be waiting for remaining bytes"
    );
    drop(download);
    drop(hold_tx);
    let _ = server.await;

    assert_eq!(
        tracker_snapshot(&cache).2,
        0,
        "in_flight_bytes must be 0 immediately after drop"
    );
    for _ in 0..50 {
        let leftover = std::fs::read_dir(tmp.path().join("images"))
            .expect("read images")
            .count();
        if leftover == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        std::fs::read_dir(tmp.path().join("images"))
            .expect("read images")
            .count(),
        0,
        "dropped download must clean up .part file"
    );
}

#[tokio::test]
async fn download_overwrites_and_content_length_self_heal_keep_bytes_exact() {
    let server = MockServer::start().await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("client");

    for (route, body) in [
        ("/v1", b"123456".as_slice()),
        ("/v2", b"1234567890".as_slice()),
        ("/v3", b"ok".as_slice()),
        ("/healed", b"123456789012".as_slice()),
    ] {
        Mock::given(method("GET"))
            .and(path(route))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(body))
            .mount(&server)
            .await;
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = cache_with_limits(tmp.path(), 20, 1, 64);

    let v1_url = format!("{}/v1", server.uri());
    let dest = cache
        .cache_file_from_request(&v1_url, "images", "asset.bin", client.get(&v1_url))
        .await
        .expect("download v1");
    assert_eq!(tracker_snapshot(&cache).1, 6);

    // Expire asset.bin and overwrite with larger (6B -> 10B), then smaller (10B -> 2B).
    let old = SystemTime::UNIX_EPOCH + Duration::from_secs(100);
    write_with_mtime(&dest, b"123456", old);
    let v2_url = format!("{}/v2", server.uri());
    cache
        .cache_file_from_request(&v2_url, "images", "asset.bin", client.get(&v2_url))
        .await
        .expect("overwrite v2");
    assert_eq!(tracker_snapshot(&cache).1, 10);

    write_with_mtime(&dest, b"1234567890", old);
    let v3_url = format!("{}/v3", server.uri());
    cache
        .cache_file_from_request(&v3_url, "images", "asset.bin", client.get(&v3_url))
        .await
        .expect("overwrite v3");
    assert_eq!(tracker_snapshot(&cache).1, 2);

    // Make counter stale-high (16B vs 2B on disk), then download 12B with Content-Length.
    let filler = cache
        .cache_document_from_bytes(&[b'f'; 14], Some("filler.pdf"))
        .await
        .expect("filler");
    std::fs::remove_file(&filler.path).expect("delete filler externally");
    let healed_url = format!("{}/healed", server.uri());
    cache
        .cache_file_from_request(&healed_url, "images", "healed.bin", client.get(&healed_url))
        .await
        .expect("content-length recount should self-heal stale-high counter");
    assert_eq!(tracker_snapshot(&cache).1, 14);
    assert_eq!(cache.calculate_cache_size().await.expect("disk"), 14);
}

#[tokio::test]
async fn chunked_download_recount_excludes_part_file_and_enforces_cap() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = cache_with_limits(tmp.path(), 20, 1, 64);

    let keep = cache
        .cache_document_from_bytes(b"ok", Some("keep.pdf"))
        .await
        .expect("keep");
    assert!(keep.path.is_file());
    let filler = cache
        .cache_document_from_bytes(&[b'f'; 14], Some("filler.pdf"))
        .await
        .expect("filler");
    assert_eq!(tracker_snapshot(&cache).1, 16);
    std::fs::remove_file(&filler.path).expect("delete filler externally");

    // Chunk 1 (8B) triggers recount excluding .part (heals 16 -> 2, reserves 8);
    // Chunk 2 (12B) exceeds 20B and takes the already-recounted fast reject path.
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind chunked");
    let chunked_url = format!(
        "http://{}/chunked.bin",
        listener.local_addr().expect("chunked addr")
    );
    let server_task = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.expect("accept chunked");
        let mut stream = BufReader::new(stream);
        let mut line = String::new();
        loop {
            line.clear();
            if stream.read_line(&mut line).await.expect("read req") == 0 || line == "\r\n" {
                break;
            }
        }
        let s = stream.get_mut();
        s.write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n8\r\n12345678\r\n")
            .await
            .expect("chunk 1");
        s.flush().await.expect("flush 1");
        tokio::time::sleep(Duration::from_millis(20)).await;
        let _ = s.write_all(b"c\r\n123456789012\r\n0\r\n\r\n").await;
        let _ = s.flush().await;
    });

    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("client");
    let err = cache
        .cache_file_from_request(
            &chunked_url,
            "images",
            "chunked.bin",
            client.get(&chunked_url),
        )
        .await
        .unwrap_err();
    let _ = server_task.await;
    assert!(
        err.to_string().contains("Cache size limit exceeded")
            && err.to_string().contains("current=2, incoming=20, max=20"),
        "unexpected chunked error: {err}"
    );
    assert_eq!(tracker_snapshot(&cache).1, 2);
    assert_eq!(tracker_snapshot(&cache).2, 0);
}

#[tokio::test]
async fn concurrent_writers_strictly_respect_max_size_under_contention() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let max_size = 50 * 1024;
    let cache = Arc::new(cache_with_limits(tmp.path(), max_size, 3600, 8192));

    let mut handles = Vec::new();
    for i in 0..64usize {
        let cache = Arc::clone(&cache);
        handles.push(tokio::spawn(async move {
            cache
                .cache_document_from_bytes(&[b'a'; 4096], Some(&format!("c-{i}.pdf")))
                .await
        }));
    }

    let mut ok_count = 0usize;
    let mut err_count = 0usize;
    for handle in handles {
        match handle.await.expect("join concurrent writer") {
            Ok(_) => ok_count += 1,
            Err(_) => err_count += 1,
        }
    }

    // floor(51200 / 4096) == 12 writes.
    assert_eq!(ok_count, 12);
    assert_eq!(err_count, 52);
    let (_, committed, in_flight, _, _) = tracker_snapshot(&cache);
    assert_eq!(committed, 12 * 4096);
    assert_eq!(in_flight, 0);
    assert_eq!(
        cache.calculate_cache_size().await.expect("disk size"),
        12 * 4096
    );
}

#[tokio::test]
async fn large_cache_writes_and_cleanup_keep_tokio_runtime_responsive() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let docs = tmp.path().join("documents");
    std::fs::create_dir_all(&docs).expect("create docs");
    for i in 0..2000usize {
        std::fs::write(docs.join(format!("seed-{i:04}.bin")), [b's'; 64]).expect("seed file");
    }

    let cache = Arc::new(cache_with_limits(
        tmp.path(),
        64 * 1024 * 1024,
        3600,
        1024 * 1024,
    ));
    let stop = Arc::new(AtomicBool::new(false));
    let ticks = Arc::new(AtomicU64::new(0));
    let stop_c = Arc::clone(&stop);
    let ticks_c = Arc::clone(&ticks);
    let timer = tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(2));
        while !stop_c.load(Ordering::Relaxed) {
            interval.tick().await;
            ticks_c.fetch_add(1, Ordering::Relaxed);
        }
    });

    for i in 0..50usize {
        cache
            .cache_document_from_bytes(&[b'n'; 128], Some(&format!("new-{i}.pdf")))
            .await
            .expect("large cache write");
    }
    let removed = cache
        .cleanup_expired(3600)
        .await
        .expect("cleanup large cache");
    assert_eq!(removed, 0);

    stop.store(true, Ordering::Relaxed);
    timer.await.expect("join timer");
    assert!(
        ticks.load(Ordering::Relaxed) > 0,
        "timer must continue ticking"
    );

    let expected = 2000 * 64 + 50 * 128;
    let (_, committed, in_flight, recount_epoch, _) = tracker_snapshot(&cache);
    assert_eq!(committed, expected);
    assert_eq!(in_flight, 0);
    assert_eq!(
        recount_epoch, 2,
        "only initial lazy scan + explicit cleanup scan"
    );
    assert_eq!(
        cache.calculate_cache_size().await.expect("disk size"),
        expected
    );
}

#[tokio::test]
async fn scan_error_when_cache_root_replaced_by_file_fails_cleanly() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path().join("cache");
    let cache = cache_with_limits(&root, 8, 60, 64);
    std::fs::remove_dir(&root).expect("remove dir");
    std::fs::write(&root, b"not-a-dir").expect("replace with file");

    let err = cache
        .write_bytes_to_cache("documents", &[b'a'; 16], "over-cap.pdf")
        .await
        .unwrap_err();
    assert!(err.to_string().contains("Cache size limit exceeded"));
    assert!(!cache.size_tracker.is_initialized());
}
