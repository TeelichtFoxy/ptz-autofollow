fn select(scores: &[f32], indices: &mut [usize]) -> usize {
    let mut count = 0;
    for (index, &score) in scores.iter().enumerate() {
        if !(f64::from(score) < 0.35) {
            indices[count] = index;
            count += 1;
        }
    }
    count
}

/// # Safety
/// Both pointers must reference valid, aligned, non-overlapping arrays of `len` elements.
#[no_mangle]
pub unsafe extern "C" fn ptz_yolo_select(
    scores: *const f32,
    indices: *mut usize,
    len: usize,
) -> usize {
    let scores = std::slice::from_raw_parts(scores, len);
    let indices = std::slice::from_raw_parts_mut(indices, len);
    select(scores, indices)
}

#[cfg(test)]
mod tests {
    use super::select;

    #[test]
    fn preserves_python_threshold_and_nan_behavior() {
        let scores = [
            0.0,
            0.35_f32,
            0.36,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut indices = [0; 6];
        let count = select(&scores, &mut indices);
        assert_eq!(&indices[..count], &[2, 3, 4]);
    }
}
