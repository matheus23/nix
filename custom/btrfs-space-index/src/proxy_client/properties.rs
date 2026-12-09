use super::*;
use proptest::prelude::*;
use std::net::Shutdown;

fn record(index: usize, payload: &[u8]) -> Vec<u8> {
    let mut record = Vec::new();
    record.extend_from_slice(&7u64.to_ne_bytes());
    record.extend_from_slice(&(256 + index as u64).to_ne_bytes());
    record.extend_from_slice(&0u64.to_ne_bytes());
    record.extend_from_slice(&108u32.to_ne_bytes());
    record.extend_from_slice(&(payload.len() as u32).to_ne_bytes());
    record.extend_from_slice(payload);
    record
}

fn search(
    server: &mut UnixStream,
    client: &mut ProxyClient,
) -> (io::Result<()>, Vec<(u64, Vec<u8>)>) {
    server.shutdown(Shutdown::Write).unwrap();
    let mut seen = Vec::new();
    let result = client.search_types(256, 256, 300, 7, &[108], |header, bytes| {
        assert_eq!((header.transid, header.offset, header.ty), (7, 0, 108));
        seen.push((header.objectid, bytes.to_vec()));
    });
    assert!(matches!(
        read_frame::<_, ProxyRequest>(server).unwrap(),
        ProxyRequest::TreeSearchStream {
            tree_id: 256, min_objectid: 256, max_objectid: 300, min_transid: 7, types,
        } if types == [108]
    ));
    (result, seen)
}

proptest! {
    #[test]
    fn search_results_are_independent_of_chunk_boundaries(
        payloads in prop::collection::vec(prop::collection::vec(any::<u8>(), 0..24), 0..12),
        records_per_chunk in 1..8usize,
    ) {
        let (stream, mut server) = UnixStream::pair().unwrap();
        let mut client = ProxyClient { stream };
        let mut expected = Vec::new();
        for (start, chunk) in payloads.chunks(records_per_chunk).enumerate() {
            let mut frames = Vec::new();
            for (i, payload) in chunk.iter().enumerate() {
                let index = start * records_per_chunk + i;
                frames.extend(record(index, payload));
                expected.push((256 + index as u64, payload.clone()));
            }
            write_frame(&mut server, &ProxyResponse::SearchChunk(frames)).unwrap();
        }
        write_frame(&mut server, &ProxyResponse::SearchDone).unwrap();
        let (result, seen) = search(&mut server, &mut client);
        result?;
        prop_assert_eq!(seen, expected);
    }

    #[test]
    fn search_rejects_an_interrupted_stream(
        payload in prop::collection::vec(any::<u8>(), 1..32),
        cut in 0..64usize,
        truncate_record in any::<bool>(),
    ) {
        let (stream, mut server) = UnixStream::pair().unwrap();
        let mut client = ProxyClient { stream };
        write_frame(&mut server, &ProxyResponse::SearchChunk(record(0, &[]))).unwrap();
        let partial = record(1, &payload);
        let expected_error = if truncate_record {
            let cut = 1 + cut % (partial.len() - 1);
            write_frame(&mut server, &ProxyResponse::SearchChunk(partial[..cut].to_vec())).unwrap();
            write_frame(&mut server, &ProxyResponse::SearchDone).unwrap();
            io::ErrorKind::InvalidData
        } else {
            // A complete item without SearchDone is still a failed scan.
            io::ErrorKind::UnexpectedEof
        };
        let (result, seen) = search(&mut server, &mut client);
        prop_assert_eq!(result.unwrap_err().kind(), expected_error);
        prop_assert_eq!(seen, vec![(256, Vec::new())]);
    }
}
