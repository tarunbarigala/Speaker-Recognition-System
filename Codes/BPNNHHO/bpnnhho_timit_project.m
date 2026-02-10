% Clear workspace and command window
clc;
clear all;

% Start timing
tic;

% Fix the random seed for reproducibility
rng('default');

% Load data
load("E:\Projecr\April03\DataSet\Testing.mat");
load("E:\Projecr\April03\DataSet\TestingLabels.mat");
load("E:\Projecr\April03\DataSet\Training.mat");
load("E:\Projecr\April03\DataSet\TrainingLabels.mat");

test_labels = TestingLabelsbin';
train_labels = TrainingLabelsbin;
train_inputs = Training;
test_inputs = Testing;
TrueClass=TestingLabels;
% Parameters
max_iterations = 5; % Increase maximum iterations
hidden_nodes1 = 32; % Increase number of hidden nodes
hidden_nodes2=64;
input_nodes = size(Training, 2); % Adjust input nodes
output_nodes=size(test_labels, 1);
% Harris Hawk Optimization (HHO) initialization
N = (input_nodes * hidden_nodes1) + (hidden_nodes1*hidden_nodes2)+(hidden_nodes2 * output_nodes)+hidden_nodes1+hidden_nodes2+output_nodes;
dim = N;
up = 1;
down = -1;
X = initializationproject_timit(N, dim, up, down);
predict = zeros(size(test_inputs, 1), 1);

for iterations = 1:max_iterations
    %calling HHO
    s = ['iteration#', num2str(iterations)];
    disp(s);
    T = 1;
    Function_name = 'F1';
    [Rabbit_Energy, Rabbit_Location, CNVG,X,input_weightsu,hidden_weightsu1,hidden_weightsu2,bi1,bi2,bi3] = optimizeWithHHOproject_timit_final(Function_name, N, T, X, train_inputs, train_labels, input_nodes, hidden_nodes1,hidden_nodes2, output_nodes);
    
    a = input_nodes * hidden_nodes1;
    input_weights = reshape(Rabbit_Location(1:a),input_nodes,hidden_nodes1);
    b = hidden_nodes1 * hidden_nodes2;
    c = a + b;
    hidden_weights1 = reshape(Rabbit_Location(a + 1:c), hidden_nodes1,hidden_nodes2);
    d=hidden_nodes2*output_nodes;
    e=c+d;
    hidden_weights2=reshape(Rabbit_Location(c+1:e),hidden_nodes2,output_nodes);
 
    f=e+hidden_nodes1;
    g=f+hidden_nodes2;
    h=g+output_nodes;
    b1=reshape(Rabbit_Location(e+1:f), hidden_nodes1, 1)';
    b2=reshape(Rabbit_Location(f+1:g), hidden_nodes2, 1)';
    b3=reshape(Rabbit_Location(g+1:h), output_nodes, 1)';
    input_weights = input_weights.* sqrt(2 / input_nodes); % Initialize weights with proper scaling
    hidden_weights1=hidden_weights1.* sqrt(2 / hidden_nodes1);
    hidden_weights2=hidden_weights2.* sqrt(2 / hidden_nodes2);
    b1=b1.*sqrt(2/input_nodes);
    b2=b2.*sqrt(2/hidden_nodes1);
    b3=b3.*sqrt(2/hidden_nodes2);
end
v1T = (test_inputs * input_weightsu)+bi1';
y1T = logsig(v1T);
v2T = (y1T * hidden_weightsu1)+bi2';
y2T = logsig(v2T);    
v3T = (y2T * hidden_weightsu2)+bi3';
y3T = logsig(v3T);

% Predicting the values for each test data input
[~, predict] = max(y3T, [], 2); 
%Display the accuracy

accuracy = sum(predict == TestingLabels) / numel(TestingLabels);
fprintf('Accuracy: %.2f%%\n', accuracy * 100);
label=TestingLabels;
predc=predict;
labels=xlsread("E:\Projecr\Final\BPNNHHO\labels.xlsx");
[confMat, Acc, Prec, Recl, Fscore, Specificity,TP,FP,FN,TN] = metrics(TestingLabels, predict);
confusionchart(confMat, labels);

fprintf('TP: %.2f\n', TP);
fprintf('FP: %.2f\n', FP);
fprintf('FN: %.2f\n', FN);
fprintf('TN: %.2f\n', TN);


fprintf('Accuracy_TP: %.2f%%\n', Acc * 100);
fprintf('Precision: %1.2f%%\n', Prec * 100);
fprintf('Recall (or) Sensitivity: %.2f%%\n', Recl * 100);
fprintf('Fscore: %.2f%%\n', Fscore * 100);
fprintf('Specificity: %.2f%%\n', Specificity * 100);
error_rate = sum(predict ~= TrueClass) / length(TrueClass);
fprintf('Error rate: %.2f%%\n', error_rate);


toc
