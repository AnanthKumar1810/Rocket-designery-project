function [results, anomalous] = layer1_step(detectors, sensor_ids, readings)
%LAYER1_STEP Push one timestep's readings through every sensor's Layer 1
%detector; returns per-sensor results map + cellstr of anomalous sensor IDs.
    results = containers.Map();
    anomalous = {};
    for i = 1:numel(sensor_ids)
        sid = sensor_ids{i};
        r = detectors(sid).update(readings(i));
        results(sid) = r;
        if is_anomaly_status(r.status)
            anomalous{end+1} = sid; %#ok<AGROW>
        end
    end
end
