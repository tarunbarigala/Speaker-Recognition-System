% Define a function for making predictions based on the K nearest neighbors
function y_pred = knn_predict(X_train, y_train, X_test, k)
  m = size(X_test, 1);
  y_pred = zeros(m, 1);
  for i = 1:m
    [neighbors, distances] = find_neighbors(X_train, y_train, X_test(i, :), k);
    y_pred(i) = mode(neighbors);
  end
end