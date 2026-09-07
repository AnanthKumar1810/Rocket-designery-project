classdef AbortFSM < handle
    %ABORTFSM Layer 4: deterministic GO/NOMINAL/ANOMALY_WATCH/ABORT state
    %machine. Direct port of AbortFSM in layer4_fsm.py. NOT ML-based, by
    %design -- no ML layer has direct abort authority. ABORT is a one-way
    %door; every other transition is reversible.
    %
    %Uses plain char/cellstr (not the MATLAB `string` class or `table`)
    %so this runs unmodified in both MATLAB and Octave.

    properties
        critical_fault_types      % cellstr
        fault_confidence_abort_threshold
        max_watch_duration
        multi_sensor_abort_count
        recovery_normal_count

        state = 'GO'               % char
        history_t = []              % numeric column
        history_old = {}            % cellstr
        history_new = {}            % cellstr
        history_reason = {}         % cellstr
    end

    properties (Access = private)
        watch_duration = 0
        recovery_streak = 0
    end

    methods
        function obj = AbortFSM(varargin)
            p = inputParser;
            % *** PLACEHOLDER JUDGMENT CALLS -- your team's mission-risk
            % decision, not something derivable from data (same caveat as
            % the Python original). ***
            addParameter(p, 'critical_fault_types', {'cavitation', 'sensor_dropout', 'turbopump_vibration_fault'});
            addParameter(p, 'fault_confidence_abort_threshold', 0.85);
            addParameter(p, 'max_watch_duration', 15);
            addParameter(p, 'multi_sensor_abort_count', 3);
            addParameter(p, 'recovery_normal_count', 10);
            parse(p, varargin{:});

            obj.critical_fault_types = p.Results.critical_fault_types;
            obj.fault_confidence_abort_threshold = p.Results.fault_confidence_abort_threshold;
            obj.max_watch_duration = p.Results.max_watch_duration;
            obj.multi_sensor_abort_count = p.Results.multi_sensor_abort_count;
            obj.recovery_normal_count = p.Results.recovery_normal_count;
        end

        function transition(obj, timestep, new_state, reason)
            if ~strcmp(new_state, obj.state)
                obj.history_t(end+1, 1) = timestep;
                obj.history_old{end+1, 1} = obj.state;
                obj.history_new{end+1, 1} = new_state;
                obj.history_reason{end+1, 1} = reason;
                obj.state = new_state;
            end
        end

        function print_history(obj)
            for i = 1:numel(obj.history_t)
                fprintf('  [t=%5d] %s -> %s (%s)\n', obj.history_t(i), ...
                    obj.history_old{i}, obj.history_new{i}, obj.history_reason{i});
            end
        end

        function state = process(obj, advisory)
            % advisory is a struct: timestep, anomalous_sensors (cellstr),
            % dtw_anomaly (logical), autoencoder_anomaly (logical),
            % predicted_fault (char), fault_confidence (double),
            % startup_complete (logical)

            if strcmp(obj.state, 'ABORT')
                state = obj.state;
                return; % terminal -- no way back
            end

            any_anomaly = ~isempty(advisory.anomalous_sensors) || ...
                advisory.dtw_anomaly || advisory.autoencoder_anomaly;

            % --- GO: waiting for startup to complete cleanly ---
            if strcmp(obj.state, 'GO')
                if any_anomaly && advisory.dtw_anomaly
                    obj.transition(advisory.timestep, 'ANOMALY_WATCH', ...
                        'anomalous startup shape (DTW) during GO');
                    obj.watch_duration = 0; % Rule 3 increments to 1 this tick
                    % fall through to ANOMALY_WATCH rules below
                elseif advisory.startup_complete
                    obj.transition(advisory.timestep, 'NOMINAL', 'startup completed cleanly');
                    state = obj.state; return;
                else
                    state = obj.state; return;
                end
            end

            % --- NOMINAL: watching for the first flag ---
            if strcmp(obj.state, 'NOMINAL')
                if any_anomaly
                    reason = sprintf('anomaly flagged (sensors=[%s], dtw=%d, ae=%d)', ...
                        strjoin(advisory.anomalous_sensors, ','), advisory.dtw_anomaly, ...
                        advisory.autoencoder_anomaly);
                    obj.transition(advisory.timestep, 'ANOMALY_WATCH', reason);
                    obj.watch_duration = 0;
                    obj.recovery_streak = 0;
                    % fall through to ANOMALY_WATCH rules below
                else
                    state = obj.state; return;
                end
            end

            % --- ANOMALY_WATCH: resolve or escalate ---
            if strcmp(obj.state, 'ANOMALY_WATCH')
                % Rule 1: confident critical-fault classification -> immediate abort
                if any(strcmp(advisory.predicted_fault, obj.critical_fault_types)) && ...
                        advisory.fault_confidence >= obj.fault_confidence_abort_threshold
                    reason = sprintf('critical fault ''%s'' at %.0f%% confidence', ...
                        advisory.predicted_fault, advisory.fault_confidence*100);
                    obj.transition(advisory.timestep, 'ABORT', reason);
                    state = obj.state; return;
                end

                % Rule 2: correlated multi-sensor anomaly -> immediate abort
                if numel(advisory.anomalous_sensors) >= obj.multi_sensor_abort_count
                    reason = sprintf('%d sensors anomalous simultaneously ([%s])', ...
                        numel(advisory.anomalous_sensors), strjoin(advisory.anomalous_sensors, ','));
                    obj.transition(advisory.timestep, 'ABORT', reason);
                    state = obj.state; return;
                end

                % Rule 3: anomaly persisted too long -> abort anyway
                if any_anomaly
                    obj.watch_duration = obj.watch_duration + 1;
                    obj.recovery_streak = 0;
                    if obj.watch_duration >= obj.max_watch_duration
                        reason = sprintf('anomaly persisted %d samples without resolving or clearing classification', ...
                            obj.watch_duration);
                        obj.transition(advisory.timestep, 'ABORT', reason);
                    end
                    state = obj.state; return;
                end

                % Rule 4: looks normal again -> count toward recovery
                obj.recovery_streak = obj.recovery_streak + 1;
                if obj.recovery_streak >= obj.recovery_normal_count
                    reason = sprintf('%d consecutive normal samples -- recovered', obj.recovery_streak);
                    obj.transition(advisory.timestep, 'NOMINAL', reason);
                    obj.watch_duration = 0;
                end
                state = obj.state; return;
            end

            state = obj.state;
        end
    end
end
