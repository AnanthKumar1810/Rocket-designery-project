classdef SensorBaseline < handle
    %SENSORBASELINE Streaming Z-score + EWMA anomaly detector for one
    %sensor channel. Direct port of SensorBaseline in layer1_baseline.py,
    %including the three documented bug fixes:
    %   1. Zero-variance lockout  -> fixed via min_std floor
    %   2. Warm-up contamination  -> fixed via two-stage warm-up /
    %                                 WARMUP_REJECTED
    %   3. Dead ewma_threshold parameter removed in the Python original
    %      (kept here as a real, used parameter, same as current Python)

    properties
        sensor_id
        window_size
        min_samples
        bootstrap_min
        z_threshold
        ewma_alpha
        ewma_threshold
        min_std
        warmup_threshold_multiplier
    end

    properties (Access = private)
        window      % circular buffer of recent values (vector)
        buf_sum
        buf_sumsq
        ewma_value
        ewma_initialized = false
        t = 0
    end

    methods
        function obj = SensorBaseline(sensor_id, varargin)
            p = inputParser;
            addParameter(p, 'window_size', 50);
            addParameter(p, 'min_samples', 20);
            addParameter(p, 'bootstrap_min', 5);
            addParameter(p, 'z_threshold', 3.0);
            addParameter(p, 'ewma_alpha', 0.2);
            addParameter(p, 'ewma_threshold', 3.0);
            addParameter(p, 'min_std', 1e-6);
            addParameter(p, 'warmup_threshold_multiplier', 2.0);
            parse(p, varargin{:});

            obj.sensor_id = sensor_id;
            obj.window_size = p.Results.window_size;
            obj.min_samples = p.Results.min_samples;
            obj.bootstrap_min = p.Results.bootstrap_min;
            obj.z_threshold = p.Results.z_threshold;
            obj.ewma_alpha = p.Results.ewma_alpha;
            obj.ewma_threshold = p.Results.ewma_threshold;
            obj.min_std = p.Results.min_std;
            obj.warmup_threshold_multiplier = p.Results.warmup_threshold_multiplier;

            obj.window = [];
            obj.buf_sum = 0.0;
            obj.buf_sumsq = 0.0;
            obj.ewma_value = 0.0;
        end

        function reset_baseline(obj)
            % Clear the rolling baseline window (but not calibration
            % parameters). Call this at a phase boundary -- e.g. after
            % startup ramp-up completes and steady-state begins -- so the
            % "normal" baseline isn't contaminated by ramp-phase values
            % that are, by design, nothing like steady-state operation.
            obj.window = [];
            obj.buf_sum = 0.0;
            obj.buf_sumsq = 0.0;
            obj.ewma_initialized = false;
            obj.t = 0;
        end

        function push(obj, value)
            obj.window(end+1) = value;
            obj.buf_sum = obj.buf_sum + value;
            obj.buf_sumsq = obj.buf_sumsq + value^2;
            if numel(obj.window) > obj.window_size
                old = obj.window(1);
                obj.window(1) = [];
                obj.buf_sum = obj.buf_sum - old;
                obj.buf_sumsq = obj.buf_sumsq - old^2;
            end
        end

        function [meanv, stdv] = mean_std(obj)
            n = numel(obj.window);
            if n == 0
                meanv = 0.0; stdv = 0.0; return;
            end
            meanv = obj.buf_sum / n;
            if n < 2
                stdv = 0.0; return;
            end
            var_ = max((obj.buf_sumsq - n*meanv^2) / (n-1), 0.0);
            stdv = sqrt(var_);
        end

        function std_eff = effective_std(obj, stdv)
            std_eff = max(stdv, obj.min_std);
        end

        function limit = ewma_control_limit(obj, std_eff, n)
            a = obj.ewma_alpha;
            factor = (a / (2 - a)) * (1 - (1 - a)^(2*n));
            sigma_ewma = std_eff * sqrt(max(factor, 0.0));
            limit = obj.ewma_threshold * sigma_ewma;
        end

        function result = update(obj, value)
            % result is a struct: sensor_id, timestep, value, z_score,
            % ewma_value, ewma_z_score, status (string)
            obj.t = obj.t + 1;

            if ~obj.ewma_initialized
                obj.ewma_value = value;
                obj.ewma_initialized = true;
            else
                obj.ewma_value = obj.ewma_alpha * value + (1 - obj.ewma_alpha) * obj.ewma_value;
            end

            n_have = numel(obj.window);

            if n_have < obj.bootstrap_min
                obj.push(value);
                result = struct('sensor_id', obj.sensor_id, 'timestep', obj.t, ...
                    'value', value, 'z_score', 0.0, 'ewma_value', obj.ewma_value, ...
                    'ewma_z_score', 0.0, 'status', 'WARMING_UP');
                return;
            end

            [meanv, stdv] = obj.mean_std();
            std_eff = obj.effective_std(stdv);
            in_warmup = n_have < obj.min_samples;
            if in_warmup
                threshold_mult = obj.warmup_threshold_multiplier;
            else
                threshold_mult = 1.0;
            end

            z = (value - meanv) / std_eff;
            z_flag = abs(z) > obj.z_threshold * threshold_mult;

            limit = obj.ewma_control_limit(std_eff, obj.t) * threshold_mult;
            ewma_dev = obj.ewma_value - meanv;
            ewma_z = ewma_dev / (limit / obj.ewma_threshold / threshold_mult);
            ewma_flag = abs(ewma_dev) > limit;

            if in_warmup
                if z_flag || ewma_flag
                    status = 'WARMUP_REJECTED';
                else
                    status = 'WARMING_UP';
                end
            elseif z_flag && ewma_flag
                status = 'ANOMALY_BOTH';
            elseif z_flag
                status = 'ANOMALY_ZSCORE';
            elseif ewma_flag
                status = 'ANOMALY_EWMA';
            else
                status = 'NORMAL';
            end

            if strcmp(status, 'NORMAL') || strcmp(status, 'WARMING_UP')
                obj.push(value);
            end

            result = struct('sensor_id', obj.sensor_id, 'timestep', obj.t, ...
                'value', value, 'z_score', z, 'ewma_value', obj.ewma_value, ...
                'ewma_z_score', ewma_z, 'status', status);
        end
    end
end
