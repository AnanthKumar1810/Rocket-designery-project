function [run, sensor_ids, dropout_target] = generate_flight_run(n_steady_samples, fault_type, fault_start, cfg)
%GENERATE_FLIGHT_RUN Port of generate_flight_run / apply_fault in
%synthetic_data.py.
%
%*** All fault signatures below (which sensors move, by how much, over
%what duration) are PLACEHOLDERS -- structurally plausible, not derived
%from your team's engine model or real fault physics. Swap in real
%signatures once available; nothing in Layers 1/4 needs to change. ***
%
%fault_type: "none", "chamber_pressure_drop", "injector_clog",
%   "turbopump_vibration_fault", "cavitation", or "sensor_dropout"
%fault_start: sample index (0-based, matching Python) fault begins, or [] for none
%cfg: containers.Map from sensor_config()
%
%Returns run as an n_steady_samples x 13 matrix (columns ordered per
%sensor_ids), plus the sensor_ids cell array and (if sensor_dropout) which
%sensor was dropped.

    sensor_ids = keys(cfg);
    n_sensors = numel(sensor_ids);
    run = zeros(n_steady_samples, n_sensors);

    dropout_target = "";
    if strcmp(fault_type, "sensor_dropout")
        dropout_target = sensor_ids{randi(n_sensors)};
    end

    for t = 0:(n_steady_samples-1)
        row = zeros(1, n_sensors);
        for i = 1:n_sensors
            sid = sensor_ids{i};
            s = cfg(sid);
            row(i) = s.nominal + s.noise_std * randn();
        end
        row = apply_fault_row(row, sensor_ids, fault_type, fault_start, t, dropout_target);
        run(t+1, :) = row;
    end
end

function row = apply_fault_row(row, sensor_ids, fault_type, fault_start, t, dropout_target)
    if strcmp(fault_type, "none") || isempty(fault_start) || t < fault_start
        return;
    end
    e = t - fault_start; % elapsed samples since fault onset

    idx = @(id) find(strcmp(sensor_ids, id), 1);

    switch fault_type
        case "chamber_pressure_drop"
            row(idx("PT-01")) = row(idx("PT-01")) - 0.08 * e;

        case "injector_clog"
            row(idx("FR-01")) = row(idx("FR-01")) - 0.02 * e;
            if e > 15
                row(idx("PT-01")) = row(idx("PT-01")) - 0.03 * (e - 15);
            end

        case "turbopump_vibration_fault"
            row(idx("VIB-01")) = row(idx("VIB-01")) + 0.15*e + 0.3*randn();
            row(idx("ST-01")) = row(idx("ST-01")) - 20*e;

        case "cavitation"
            row(idx("PT-05")) = row(idx("PT-05")) + (3 + 0.2*e) * randn();
            row(idx("PT-06")) = row(idx("PT-06")) + (3 + 0.2*e) * randn();
            row(idx("VIB-01")) = row(idx("VIB-01")) + 0.5 + 0.4*randn();

        case "sensor_dropout"
            row(idx(dropout_target)) = 0.0;

        otherwise
            error("generate_flight_run:unknownFault", "unknown fault_type: %s", fault_type);
    end
end
