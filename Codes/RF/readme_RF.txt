clear all;
clc;
close all;

load("E:\Projecr\April06\Dataset100\10speakers\Testing.mat");
load("E:\Projecr\April06\Dataset100\10speakers\TestingLabels.mat");
load("E:\Projecr\April06\Dataset100\10speakers\Training.mat");
load("E:\Projecr\April06\Dataset100\10speakers\TrainingLabels.mat");
rng("default");
X_train= Training(:,:);
y_train= TrainingLabels(:,:);
X_test= Testing(:,:);
y_test= TestingLabels(:,:);
TrueClass=TestingLabels;
% Define the number of trees in the forest
numTrees =50;

% Initialize the forest with empty trees
forest = cell(numTrees, 1);

% Train each tree in the forest
for i = 1:numTrees
    % Randomly select a subset of the training data for each tree
    idx = randi(size(X_train, 1), size(X_train, 1), 1);
    X_subset = X_train(idx, :);
    y_subset = y_train(idx, :);

    % Train a decision tree classifier on the subset of the data
    tree = fitctree(X_subset, y_subset);
    forest{i} = tree;
end

% Predict the labels for the test data using all trees in the forest
y_pred = zeros(size(y_test));
for i = 1:numTrees
    tree = forest{i};
    y_pred_tree = predict(tree, X_test);
    
end


% Calculate the accuracy of the classifier
%accuracy = mean(y_pred_tree == y_test);
%fprintf('accuracy: %.2f%%\n', accuracy * 100);
predict=y_pred_tree;


labels = {'1', '2', '3', '4', '5', '6', '7', '8', '9', '10'};
%TrueClass = categorical(TestingLabels, 1:10, {'1','2','3','4','5','6','7','8','9','10'});

[confMat, Acc, Prec, Recl, Fscore, Specificity,TP,FP,FN,TN] = metrics(TrueClass, predict);
%confusionchart(confMat, labels);

fprintf('TP: %.2f%%\n', TP);
fprintf('FP: %.2f%%\n', FP);
fprintf('FN: %.2f%%\n', FN);
fprintf('TN: %.2f%%\n', TN);

fprintf('Accuracy_TP: %.2f%%\n', Acc * 100);
error_rate = sum(predict ~= TrueClass) / length(TrueClass);
fprintf('Error rate: %.2f%%\n', error_rate);
fprintf('Precision: %1.2f%%\n', Prec * 100);
fprintf('Recall (or) Sensitivity: %.2f%%\n', Recl * 100);
fprintf('Fscore: %.2f%%\n', Fscore * 100);
fprintf('Specificity: %.2f%%\n', Specificity * 100);


