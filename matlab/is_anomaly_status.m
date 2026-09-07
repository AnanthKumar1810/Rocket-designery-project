function tf = is_anomaly_status(status)
%IS_ANOMALY_STATUS True if a Layer 1 status string counts as an anomaly.
    tf = any(strcmp(status, {'ANOMALY_ZSCORE', 'ANOMALY_EWMA', 'ANOMALY_BOTH'}));
end
