classdef NearestCentroidClassifier < handle
    %NEARESTCENTROIDCLASSIFIER Layer 3 equivalent: "given something is
    %already suspected, what kind of fault does this Z-score pattern most
    %resemble?"
    %
    %NOTE ON FIDELITY: the Python original (layer3_classifier.py) uses an
    %sklearn RandomForestClassifier (200 trees, max_depth=6,
    %class_weight="balanced"). Base MATLAB has no drop-in equivalent
    %without the Statistics and Machine Learning Toolbox's
    %TreeBagger/fitcensemble. This uses nearest-centroid classification on
    %the same feature vector (per-sensor Z-scores) instead -- a simpler
    %but real and transparent classifier: each fault class's centroid is
    %the mean Z-score vector across its training samples, and a new sample
    %is labeled by whichever centroid it's closest to (Euclidean
    %distance), with a softmax-style confidence over the distances. If you
    %have fitcensemble available, swap predict() for that call and the
    %rest of the pipeline (Layer 4) is unaffected, since it only consumes
    %(label, confidence).

    properties
        classes         % 1 x k cellstr of fault labels seen in training
        centroids        % k x d matrix, one centroid per class
    end

    methods
        function obj = NearestCentroidClassifier(X_train, y_train)
            % X_train: n x d matrix of Z-score feature vectors
            % y_train: n x 1 cellstr of fault labels (incl. 'nominal')
            obj.classes = unique(y_train); % cellstr in, cellstr out
            k = numel(obj.classes);
            d = size(X_train, 2);
            obj.centroids = zeros(k, d);
            for i = 1:k
                mask = strcmp(y_train, obj.classes{i});
                obj.centroids(i, :) = mean(X_train(mask, :), 1);
            end
        end

        function [label, confidence, probs] = predict(obj, x_row)
            k = numel(obj.classes);
            dists = zeros(1, k);
            for i = 1:k
                dists(i) = norm(x_row - obj.centroids(i, :));
            end
            % softmax over negative distances -> "confidence" that sums to 1
            neg = -dists;
            neg = neg - max(neg); % numerical stability
            w = exp(neg);
            probs = w / sum(w);
            [confidence, idx] = max(probs);
            label = obj.classes{idx};
        end
    end
end
