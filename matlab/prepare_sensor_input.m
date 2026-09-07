%% prepare_sensor_input.m
% Builds the `sensor_input` timeseries that FDIR_Pipeline.slx's
% "Sensor Readings" (From Workspace) block reads. Run this BEFORE
% build_fdir_simulink / sim('FDIR_Pipeline').
%
% Reuses the same tested data-generation functions as run_simulation.m
% (generate_flight_run.m, generate_startup_sequence.m) so the Simulink
% run and the plain-MATLAB run see identical flight physics.

clear sensor_input;
rng(42);

FAULT_TYPE  = "cavitation";   % change to try other faults, or "none"
FAULT_START = 40;
N_STARTUP   = 30;
N_STEADY    = 100;

cfg = sensor_config();
sensor_ids = keys(cfg);
n_sensors = numel(sensor_ids);
startup_key_sensors = ["PT-01", "FR-01", "FR-02", "ST-01"];

% --- startup phase rows ---
startup_seq = containers.Map();
for i = 1:numel(startup_key_sensors)
    startup_seq(startup_key_sensors(i)) = generate_startup_sequence(startup_key_sensors(i), N_STARTUP, 0.15, cfg);
end
startup_rows = zeros(N_STARTUP, n_sensors);
for t = 1:N_STARTUP
    for i = 1:n_sensors
        sid = sensor_ids{i};
        if isKey(startup_seq, sid)
            seq = startup_seq(sid);
            startup_rows(t, i) = seq(t);
        else
            s = cfg(sid);
            startup_rows(t, i) = s.nominal + s.noise_std * randn();
        end
    end
end

% --- steady-state phase rows (with fault injected) ---
if FAULT_TYPE == "none"
    [steady_rows, ~] = generate_flight_run(N_STEADY, "none", [], cfg);
else
    [steady_rows, ~] = generate_flight_run(N_STEADY, FAULT_TYPE, FAULT_START, cfg);
end

all_rows = [startup_rows; steady_rows];       % (N_STARTUP+N_STEADY) x 13
t_vec = (1:size(all_rows,1))';                  % 1-second fixed step, matches FixedStep=1

% Simulink "From Workspace" wants a [time, data...] matrix by default,
% or a Simulink.SimulationData.Dataset / timeseries object. Using the
% simple struct-with-time form here, which From Workspace also accepts:
sensor_input = struct('time', t_vec, 'signals', struct('values', all_rows, 'dimensions', n_sensors));

fprintf('sensor_input ready: %d timesteps x %d sensors (fault=%s @ t=%d)\n', ...
    size(all_rows,1), n_sensors, FAULT_TYPE, N_STARTUP + FAULT_START);
fprintf('Now run: build_fdir_simulink, then sim(''FDIR_Pipeline'')\n');
