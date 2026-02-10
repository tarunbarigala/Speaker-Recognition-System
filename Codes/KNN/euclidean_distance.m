function d = euclidean_distance(p1, p2)
    % Calculate the Euclidean distance between two points
    d = sqrt(sum((p1 - p2) .^ 2));
end