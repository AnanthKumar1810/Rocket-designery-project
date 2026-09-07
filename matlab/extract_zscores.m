function z_vec = extract_zscores(results, sensor_ids)
%EXTRACT_ZSCORES Pull the current Z-score vector out of a Layer 1 results map.
    z_vec = zeros(1, numel(sensor_ids));
    for i = 1:numel(sensor_ids)
        r = results(sensor_ids{i});
        z_vec(i) = r.z_score;
    end
end
