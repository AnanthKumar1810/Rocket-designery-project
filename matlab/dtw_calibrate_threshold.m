function threshold = dtw_calibrate_threshold(golden_runs, k)
%DTW_CALIBRATE_THRESHOLD Self-calibrating DTW threshold, port of the
%threshold logic in StartupDTWDetector (layer2a_dtw.py). Requires >= 2
%golden (confirmed-healthy) runs; computes every pairwise DTW distance
%BETWEEN golden runs and sets:
%   threshold = mean(pairwise) + max(k*std(pairwise), 0.05*mean, 1e-6)
%
%golden_runs: cell array of row vectors (one startup sequence each)
%k: safety-margin multiplier (default 3.0 in the Python original)

    if nargin < 2
        k = 3.0;
    end
    n = numel(golden_runs);
    if n < 2
        error("dtw_calibrate_threshold:tooFewRuns", "need >= 2 golden runs");
    end

    dists = [];
    for i = 1:n
        for j = (i+1):n
            dists(end+1) = dtw_distance(golden_runs{i}, golden_runs{j}); %#ok<AGROW>
        end
    end

    m = mean(dists);
    s = std(dists);
    threshold = m + max([k*s, 0.05*m, 1e-6]);
end
