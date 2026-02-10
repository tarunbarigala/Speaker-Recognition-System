clc;
clear all;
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

% Split data into training and testing sets (you can use other methods like cross-validation)
%[Training, Testing, TrainingLabels, TestingLabels] = splitData(features, labels, 0.8); % 80% training, 20% testing
% Train the SVM model
svmModel = fitcecoc(X_train,y_train); % Fit a multiclass SVM model

% Predict labels for the test data
predictions = predict(svmModel, X_test);


predict=predictions;
%{ 
%Display the accuracy
% Evaluate the accuracy
accuracy = sum(predictions == y_test) / numel(y_test);
fprintf('Accuracy: %.2f%%\n', accuracy * 100);
%}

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


