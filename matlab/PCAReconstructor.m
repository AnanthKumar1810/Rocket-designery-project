classdef PCAReconstructor < handle
    %PCARECONSTRUCTOR Layer 2B equivalent: steady-state, all-13-sensors-at-
    %once anomaly detector via PCA reconstruction error.
    %
    %NOTE ON FIDELITY: the Python original (layer2b_autoencoder.py) uses
    %an sklearn MLPRegressor autoencoder (nonlinear, tanh bottleneck).
    %Base MATLAB has no equivalent without the Deep Learning / Statistics
    %Toolbox trainAutoencoder function, so this uses PCA reconstruction
    %error instead -- mathematically a *linear* autoencoder, and a
    %standard, real technique for exactly this "does this operating point
    %look like training data" problem. Same self-calibrated-threshold
    %philosophy as the Python version:
    %   threshold = mean(training_errors) + k * std(training_errors)
    %If you have the Deep Learning Toolbox, swap `reconstruct()` for
    %trainAutoencoder/predict and nothing else needs to change.

    properties
        mu              % 1 x d mean vector used to center data
        sigma           % 1 x d std vector used to scale data
        coeff           % d x d PCA loadings (all components kept)
        n_components    % number of principal components kept as the
                         % "bottleneck" (analogous to hidden_size)
        threshold
    end

    methods
        function obj = PCAReconstructor(X_train, n_components, k_threshold)
            % X_train: n x d matrix of nominal (healthy) steady-state
            % readings, one row per sample, columns in sensor_ids order.
            if nargin < 3
                k_threshold = 4.0; % same default as Python's k_threshold
            end
            obj.mu = mean(X_train, 1);
            obj.sigma = std(X_train, 0, 1);
            obj.sigma(obj.sigma == 0) = 1e-6;

            Xs = (X_train - obj.mu) ./ obj.sigma;
            % PCA via SVD on the mean-centered (already scaled, zero-mean
            % since we standardized) data -- avoids depending on the
            % Statistics Toolbox / Octave's statistics package pca().
            [~, ~, V] = svd(Xs, 'econ');
            obj.coeff = V;
            d = size(Xs, 2);
            obj.n_components = min(n_components, d);

            errors = obj.reconstruction_errors(X_train);
            obj.threshold = mean(errors) + k_threshold * std(errors);
        end

        function Xs = scale(obj, X)
            Xs = (X - obj.mu) ./ obj.sigma;
        end

        function [total_err, per_sensor_err] = reconstruct_one(obj, x_row)
            xs = obj.scale(x_row);
            W = obj.coeff(:, 1:obj.n_components);
            projected = xs * W;              % bottleneck
            recon = projected * W';          % reconstruction in scaled space
            per_sensor_err = (xs - recon).^2;
            total_err = mean(per_sensor_err);
        end

        function errs = reconstruction_errors(obj, X)
            n = size(X, 1);
            errs = zeros(n, 1);
            for i = 1:n
                errs(i) = obj.reconstruct_one(X(i, :));
            end
        end

        function [is_anomaly, total_err, per_sensor_err] = evaluate(obj, x_row)
            [total_err, per_sensor_err] = obj.reconstruct_one(x_row);
            is_anomaly = total_err > obj.threshold;
        end
    end
end
