clc;
clear all;
close all;
tic
rng("default");
load("E:\Projecr\April03\DataSet\Testing.mat");
load("E:\Projecr\April03\DataSet\TestingLabels.mat");
load("E:\Projecr\April03\DataSet\Training.mat");
load("E:\Projecr\April03\DataSet\TrainingLabels.mat");
test_labels = TestingLabelsbin';
TrainData = Training;
train_labels = TrainingLabelsbin;
TestData = Testing;
TrueClass = TestingLabels;


% Parameters
eta = 0.08; % Adjust learning rate
epochs = 8500;
predict = zeros(size(TestData, 1), 1);
I = size(TrainData, 2);
H1 = 32;
H2 = 64;
O = size(train_labels, 2);

wH = randn(I, H1) .* sqrt(2 / I); % Initialize weights with proper scaling
wH2 = randn(H1, H2) .* sqrt(2 / H1);
wO = randn(H2, O) .* sqrt(2 / H2);
b1 = randn(H1,1) .* sqrt(2 / I); % Initialize weights with proper scaling
b2 = randn(H2,1) .* sqrt(2 / H1);
b3 = randn(O,1) .* sqrt(2 / H2);

E = zeros(1, epochs);

tic;
disp('Training the Neural Network...');

for t = 1:epochs
    X = ['Epoch#', num2str(t)];
    disp(X);
    for k = 1:length(TrainData)
        % FORWARD PASS
        %r = randi(length(TrainData)); % Use randi for random integer index
        a = TrainData(k, :);
        v1 = (a * wH)+b1';
        y1 = logsig(v1);
        v2 = (y1 * wH2)+b2';
        y2 = logsig(v2);
        v3 = (y2 * wO)+b3';
        y3 = logsig(v3);

        % ERROR CALCULATION
        e = train_labels(k, :) - y3;

        % BACKWARD PASS
        dO = dlogsig(v3, y3) .* e;
        dH2 = dlogsig(v2, y2) .* (dO * wO');
        dH1 = dlogsig(v1, y1) .* (dH2 * wH2');

        % WEIGHT UPDATES
        wO = wO + eta * y2' * dO;
        wH2 = wH2 + eta * y1' * dH2;
        wH = wH + eta * a' * dH1;
    end

    % Error after each epoch
    E(t) = sum(e.^2) / length(TrainData);

   
end
 % Testing the TestData using the updated weight matrices
v1T = (TestData * wH)+b1';
y1T = logsig(v1T);
v2T = (y1T * wH2)+b2';
y2T = logsig(v2T);
v3T = (y2T * wO)+b3';  
y3T = logsig(v3T);
% Predicting the values for each TestData input
[~, predict] = max(y3T, [], 2);

 %{
%Display the accuracy
% Evaluate the accuracy
accuracy = sum(predict == TestingLabels) / numel(TestingLabels);
fprintf('Accuracy: %.2f%%\n', accuracy * 100);
%}

% Display confusion matrix and metrics
labels = xlsread("E:\Projecr\Final\BPNN\labels.xlsx");
[confMat, Acc, Prec, Recl, Fscore, Specificity,TP,FP,FN,TN] = metrics(TestingLabels, predict);
confusionchart(confMat, labels);

fprintf('TP: %.2f\n', TP);
fprintf('FP: %.2f\n', FP);
fprintf('FN: %.2f\n', FN);
fprintf('TN: %.2f\n', TN);

fprintf('Accuracy_TP: %.2f%%\n', Acc * 100);
error_rate = sum(predict ~= TrueClass) / length(TrueClass);
fprintf('Error rate: %.2f%%\n', error_rate);
fprintf('Precision: %1.2f%%\n', Prec * 100);
fprintf('Recall (or) Sensitivity: %.2f%%\n', Recl * 100);
fprintf('Fscore: %.2f%%\n', Fscore * 100);
fprintf('Specificity: %.2f%%\n', Specificity * 100);
%save("E:\projecr\Final\BPNNHHO\weights_hho.mat","wH","wH2","wO","b1","b2","b3");
toc