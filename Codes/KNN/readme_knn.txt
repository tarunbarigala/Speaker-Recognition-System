tic
clear all
clc

load("E:\Projecr\April06\Dataset100\10speakers\Testing.mat");
load("E:\Projecr\April06\Dataset100\10speakers\TestingLabels.mat");
load("E:\Projecr\April06\Dataset100\10speakers\Training.mat");
load("E:\Projecr\April06\Dataset100\10speakers\TrainingLabels.mat");

X_train= Training(:,:);
y_train= TrainingLabels(:,:);
X_test= Testing(:,:);
y_test= TestingLabels(:,:);
TrueClass=TestingLabels;
X_train=double(X_train)/50;
X_test=double(X_test)/50;
% Train the KNN classifier on the training data
k = 2;
y_pred_train = knn_predict(X_train, y_train, X_train, k);
train_accuracy = sum(y_pred_train == y_train) / length(y_train);

% Test the KNN classifier on the testing data
y_pred_test = knn_predict(X_train, y_train, X_test, k);
test_accuracy = sum(y_pred_test == y_test) / length(y_test);
predict=y_pred_test;
% Report the accuracy of the classifier
%fprintf('Train accuracy: %.2f%%\n', train_accuracy * 100);
%fprintf('Test accuracy: %.2f%%\n', test_accuracy * 100);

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
toc