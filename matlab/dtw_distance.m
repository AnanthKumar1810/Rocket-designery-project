function d = dtw_distance(a, b)
%DTW_DISTANCE Classic Dynamic Time Warping distance, normalized by path
%length. Direct port of dtw_distance() in layer2a_dtw.py.
%   cost(i,j) = |a(i)-b(j)| + min(cost(i-1,j), cost(i,j-1), cost(i-1,j-1))

    n = numel(a);
    m = numel(b);
    cost = inf(n+1, m+1);
    cost(1,1) = 0;
    for i = 1:n
        for j = 1:m
            c = abs(a(i) - b(j));
            best_prev = min([cost(i, j+1), cost(i+1, j), cost(i, j)]);
            cost(i+1, j+1) = c + best_prev;
        end
    end
    d = cost(n+1, m+1) / (n + m);
end
