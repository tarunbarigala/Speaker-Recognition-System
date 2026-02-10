% Define a function for finding the K nearest neighbors to a given test sample
function [neighbors, distances] = find_neighbors(X_train, y_train, x_test, k)
  n = size(X_train, 1);
  distances = zeros(n, 1);
  for i = 1:n
    distances(i) = euclidean_distance(X_train(i, :), x_test);
  end
  [distances, indices] = sort(distances);
  neighbors = y_train(indices(1:k), :);
end