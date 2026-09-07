function detectors = build_layer1(cfg, sensor_ids)
%BUILD_LAYER1 Instantiate one SensorBaseline per sensor.
    detectors = containers.Map();
    for i = 1:numel(sensor_ids)
        sid = sensor_ids{i};
        s = cfg(sid);
        min_std = max(s.noise_std * 0.3, 1e-6);
        detectors(sid) = SensorBaseline(sid, 'window_size', 50, 'min_samples', 20, ...
            'bootstrap_min', 5, 'z_threshold', 3.0, 'ewma_alpha', 0.2, ...
            'ewma_threshold', 3.0, 'min_std', min_std, 'warmup_threshold_multiplier', 2.0);
    end
end
