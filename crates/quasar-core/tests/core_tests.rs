use quasar_core::bands::Band8;

#[test]
fn band8_math_operations() {
    let a = Band8::new([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let b = Band8::new([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]);

    let sum = a.add(&b);
    assert_eq!(sum.0[0], 1.5);
    assert_eq!(sum.0[7], 12.0);

    let diff = a.sub(&b);
    assert_eq!(diff.0[0], 0.5);
    assert_eq!(diff.0[7], 4.0);

    let prod = a.mul(&b);
    assert_eq!(prod.0[0], 0.5);
    assert_eq!(prod.0[7], 32.0);

    let scaled = a.scale(2.0);
    assert_eq!(scaled.0[0], 2.0);
    assert_eq!(scaled.0[7], 16.0);

    let lerped = a.lerp(&b, 0.5);
    assert!((lerped.0[0] - 0.75).abs() < 1e-6);
    assert!((lerped.0[7] - 6.0).abs() < 1e-6);

    let gain_db = Band8::splat(-6.0);
    let gained = Band8::splat(1.0).apply_gain_db(&gain_db);
    assert!((gained.0[0] - 0.501187).abs() < 1e-3);

    let db = Band8::splat(1.0).to_db();
    assert!((db.0[0] - 0.0).abs() < 1e-5);

    let db2 = Band8::zeros().to_db();
    assert_eq!(db2.0[0], -160.0);

    assert!((Band8::new([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).sum() - 36.0).abs() < 1e-6);
    assert!((Band8::new([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).mean() - 4.5).abs() < 1e-6);
}

// ── band8_lerp_accuracy ───────────────────────────────────────────────

#[test]
fn band8_lerp_accuracy() {
    let a = Band8::new([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]);
    let b = Band8::new([20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0]);

    let at0 = a.lerp(&b, 0.0);
    for i in 0..8 {
        assert!((at0.0[i] - a.0[i]).abs() < 1e-6);
    }

    let at1 = a.lerp(&b, 1.0);
    for i in 0..8 {
        assert!((at1.0[i] - b.0[i]).abs() < 1e-6);
    }

    let at05 = a.lerp(&b, 0.5);
    for i in 0..8 {
        let expected = (a.0[i] + b.0[i]) * 0.5;
        assert!((at05.0[i] - expected).abs() < 1e-6);
    }
}
