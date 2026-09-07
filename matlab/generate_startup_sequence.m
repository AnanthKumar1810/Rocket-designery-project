function seq = generate_startup_sequence(sensor_id, n_points, jitter, cfg)
%GENERATE_STARTUP_SEQUENCE Port of generate_startup_sequence in
%synthetic_data.py. Ramp from ~5% of nominal to 100% of nominal over
%n_points, with per-run timing jitter (controls how "different" golden
%runs look from each other -- used to build the DTW golden-run library).

    s = cfg(sensor_id);
    nominal = s.nominal;
    noise = s.noise_std;
    start_val = nominal * 0.05;
    seq = zeros(1, n_points);
    for i = 0:(n_points-1)
        frac = i / max(n_points - 1, 1);
        warped_frac = min(frac * (1 + jitter * (2*rand()-1)), 1.0);
        value = start_val + (nominal - start_val) * warped_frac;
        seq(i+1) = value + noise * 0.3 * randn();
    end
end
