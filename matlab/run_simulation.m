%% run_simulation.m
% Full 4-layer FDIR pipeline simulation, MATLAB/Octave port of
% run_full_demo.py (+ pipeline.py / train_layer3.py wiring), for the
% 900 kg LOX/RP-1 suborbital rocket project.
%
% *** PLACEHOLDER DATA, same caveat as the Python original ***
% Every layer's MATH is real (Z-score+EWMA control charts, DTW, PCA
% reconstruction error, nearest-centroid classification, the FSM's
% deterministic rules). What's a placeholder is: sensor_config.m's
% nominal/noise values, and generate_flight_run.m's fault signatures.
% Swap those two files' numbers for real values once your propulsion
% sub-team / real sensor data is available -- nothing else changes.
%
% Uses only char/cellstr (no MATLAB `string` class), so this runs
% unmodified in both MATLAB and Octave.
%
% USAGE:
%   >> run_simulation
% Change FAULT_TYPE below to any of:
%   'none', 'chamber_pressure_drop', 'injector_clog',
%   'turbopump_vibration_fault', 'cavitation', 'sensor_dropout'

clear; clc; close all;
rand('seed', 42); randn('seed', 42); % Octave-compatible seeding
try, rng(42); catch, end             % MATLAB-preferred seeding, ignored if unavailable

%% ------------------------- CONFIGURATION -------------------------
FAULT_TYPE   = 'cavitation';  % <-- change this to try other faults
FAULT_START  = 40;            % sample index (0-based) fault begins
N_STEADY     = 100;           % steady-state samples to simulate
N_STARTUP    = 30;            % startup-phase samples
N_GOLDEN     = 6;             % golden (healthy) startup runs for DTW calibration

cfg = sensor_config();
sensor_ids = keys(cfg);
n_sensors = numel(sensor_ids);
startup_key_sensors = {'PT-01', 'FR-01', 'FR-02', 'ST-01'};

fprintf('=== FDIR Pipeline Simulation: fault_type=''%s'', injected at t=%d ===\n\n', ...
    FAULT_TYPE, FAULT_START);

%% ------------------- LAYER 2A: CALIBRATE DTW GOLDEN RUNS -------------------
golden_runs = containers.Map();
dtw_thresholds = containers.Map();
for i = 1:numel(startup_key_sensors)
    sid = startup_key_sensors{i};
    runs = cell(1, N_GOLDEN);
    for g = 1:N_GOLDEN
        runs{g} = generate_startup_sequence(sid, N_STARTUP, 0.15, cfg);
    end
    golden_runs(sid) = runs;
    dtw_thresholds(sid) = dtw_calibrate_threshold(runs, 3.0);
end

%% ------------------- LAYER 2B: TRAIN PCA RECONSTRUCTOR ON NOMINAL DATA -------------------
N_NOMINAL_TRAIN = 300;
X_nominal = zeros(N_NOMINAL_TRAIN, n_sensors);
for t = 1:N_NOMINAL_TRAIN
    for i = 1:n_sensors
        s = cfg(sensor_ids{i});
        X_nominal(t, i) = s.nominal + s.noise_std * randn();
    end
end
pca_model = PCAReconstructor(X_nominal, 6, 4.0); % 6 components ~ "hidden_size=6" bottleneck

%% ------------------- LAYER 3: TRAIN NEAREST-CENTROID CLASSIFIER -------------------
fault_types_all = {'chamber_pressure_drop', 'injector_clog', ...
    'turbopump_vibration_fault', 'cavitation', 'sensor_dropout'};

X_train_l3 = [];
y_train_l3 = {};

for f = 1:numel(fault_types_all)
    ft = fault_types_all{f};
    run = generate_flight_run(N_STEADY, ft, 20, cfg);
    detectors = build_layer1(cfg, sensor_ids);
    for t = 1:N_STEADY
        [results, ~] = layer1_step(detectors, sensor_ids, run(t, :));
        z_vec = extract_zscores(results, sensor_ids);
        if t > 25 % after fault has had time to develop
            X_train_l3(end+1, :) = z_vec; %#ok<AGROW>
            y_train_l3{end+1, 1} = ft;    %#ok<AGROW>
        end
    end
end
% Nominal ("no fault") training samples too, so the classifier can say
% "nominal" instead of being forced to pick a fault type.
run_nom = generate_flight_run(N_STEADY, 'none', [], cfg);
detectors = build_layer1(cfg, sensor_ids);
for t = 1:N_STEADY
    [results, ~] = layer1_step(detectors, sensor_ids, run_nom(t, :));
    z_vec = extract_zscores(results, sensor_ids);
    if t > 25
        X_train_l3(end+1, :) = z_vec; %#ok<AGROW>
        y_train_l3{end+1, 1} = 'nominal'; %#ok<AGROW>
    end
end

classifier = NearestCentroidClassifier(X_train_l3, y_train_l3);

%% ------------------- GENERATE THE FLIGHT TO EVALUATE -------------------
if strcmp(FAULT_TYPE, 'none')
    [flight, ~, dropout_target] = generate_flight_run(N_STEADY, 'none', [], cfg);
else
    [flight, ~, dropout_target] = generate_flight_run(N_STEADY, FAULT_TYPE, FAULT_START, cfg);
end
if strcmp(FAULT_TYPE, 'sensor_dropout')
    fprintf('(sensor_dropout target this run: %s)\n\n', dropout_target);
end

startup_seq = containers.Map();
for i = 1:numel(startup_key_sensors)
    startup_seq(startup_key_sensors{i}) = generate_startup_sequence(startup_key_sensors{i}, N_STARTUP, 0.15, cfg);
end

%% ------------------- RUN THE FULL PIPELINE -------------------
detectors = build_layer1(cfg, sensor_ids);
fsm = AbortFSM();

log_t = [];
log_state = {};
log_nanom = [];
log_pt01 = [];
log_predicted = {};
log_confidence = [];

% --- Startup phase ---
for t = 1:N_STARTUP
    readings = zeros(1, n_sensors);
    for i = 1:n_sensors
        sid = sensor_ids{i};
        if isKey(startup_seq, sid)
            seq = startup_seq(sid);
            readings(i) = seq(t);
        else
            s = cfg(sid);
            readings(i) = s.nominal + s.noise_std * randn();
        end
    end
    [results, anomalous] = layer1_step(detectors, sensor_ids, readings);

    dtw_anomaly = false;
    if t == N_STARTUP
        for i = 1:numel(startup_key_sensors)
            sid = startup_key_sensors{i};
            live_seq = startup_seq(sid);
            runs = golden_runs(sid);
            best = inf;
            for g = 1:numel(runs)
                best = min(best, dtw_distance(live_seq, runs{g}));
            end
            if best > dtw_thresholds(sid)
                dtw_anomaly = true;
            end
        end
    end

    advisory = struct('timestep', t, 'anomalous_sensors', {anomalous}, ...
        'dtw_anomaly', dtw_anomaly, 'autoencoder_anomaly', false, ...
        'predicted_fault', 'nominal', 'fault_confidence', 0.0, ...
        'startup_complete', (t == N_STARTUP));
    state = fsm.process(advisory);

    log_t(end+1) = t; log_state{end+1} = state; %#ok<*SAGROW>
    log_nanom(end+1) = numel(anomalous);
    log_pt01(end+1) = readings(strcmp(sensor_ids, 'PT-01'));
end

% --- Reset Layer 1 baselines at the startup->steady-state boundary ---
% (Bug found and fixed during testing: without this, every sensor's
% rolling window is still full of startup-ramp values, so the first
% steady-state readings look like a jump and the FSM false-aborts
% almost immediately -- even with FAULT_TYPE = 'none'.)
for i = 1:numel(sensor_ids)
    d = detectors(sensor_ids{i});
    d.reset_baseline();
end

% --- Steady-state phase ---
for t = 1:N_STEADY
    readings = flight(t, :);
    [results, anomalous] = layer1_step(detectors, sensor_ids, readings);
    [ae_anomaly, ~, ~] = pca_model.evaluate(readings);

    predicted_fault = 'nominal';
    confidence = 0.0;
    if ~isempty(anomalous) || ae_anomaly
        z_vec = extract_zscores(results, sensor_ids);
        [predicted_fault, confidence] = classifier.predict(z_vec);
    end

    advisory = struct('timestep', N_STARTUP + t, 'anomalous_sensors', {anomalous}, ...
        'dtw_anomaly', false, 'autoencoder_anomaly', ae_anomaly, ...
        'predicted_fault', predicted_fault, 'fault_confidence', confidence, ...
        'startup_complete', true);
    state = fsm.process(advisory);

    log_t(end+1) = N_STARTUP + t;
    log_state{end+1} = state;
    log_nanom(end+1) = numel(anomalous);
    log_pt01(end+1) = readings(strcmp(sensor_ids, 'PT-01'));
    log_predicted{end+1} = predicted_fault;
    log_confidence(end+1) = confidence;
end

%% ------------------- PRINT FSM TRANSITION HISTORY -------------------
fprintf('--- FSM transition history ---\n');
fsm.print_history();
fprintf('\nFinal FSM state: %s\n\n', fsm.state);

%% ------------------- PLOTS -------------------
figure('Name', 'FDIR Pipeline Simulation', 'Position', [100 100 1000 800]);

subplot(3,1,1);
plot(log_t, log_pt01, 'LineWidth', 1.3); hold on;
xline_compat(N_STARTUP, 'k--', 'startup complete');
if ~strcmp(FAULT_TYPE, 'none')
    xline_compat(N_STARTUP + FAULT_START, 'r--', 'fault injected');
end
ylabel('PT-01 Chamber Pressure (bar)');
title(sprintf('FDIR Simulation -- fault type: %s', FAULT_TYPE));
grid on;

subplot(3,1,2);
stairs(log_t, log_nanom, 'LineWidth', 1.3);
ylabel('# anomalous sensors (Layer 1)');
grid on;

subplot(3,1,3);
state_order = {'GO','NOMINAL','ANOMALY_WATCH','ABORT'};
state_num = zeros(size(log_state));
for i = 1:numel(log_state)
    state_num(i) = find(strcmp(state_order, log_state{i})) - 1;
end
stairs(log_t, state_num, 'LineWidth', 1.6, 'Color', [0.85 0.1 0.1]);
set(gca, 'YTick', 0:3, 'YTickLabel', state_order);
ylim([-0.5 3.5]);
xlabel('Timestep');
ylabel('FSM state');
grid on;

print(gcf, 'fdir_simulation_plot.png', '-dpng', '-r150');
fprintf('Saved plot to fdir_simulation_plot.png\n');
fprintf('Simulation complete. Try changing FAULT_TYPE at the top of this script.\n');

% Helper functions (build_layer1, layer1_step, extract_zscores,
% xline_compat) live in their own .m files alongside this script --
% Octave doesn't reliably support local functions inside script files.
