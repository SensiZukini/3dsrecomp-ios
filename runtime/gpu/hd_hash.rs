#[no_mangle]
pub unsafe extern "C" fn hd_hash(data: *const u8, size: usize) -> u64 {
    cityhasher::hash(std::slice::from_raw_parts(data, size))
}
