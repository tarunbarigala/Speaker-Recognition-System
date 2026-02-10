tic
clear all
clc

%load data
load('Testing10.mat')
load('Training40.mat')
load('gtruth40Bp.mat')
load('tclass10BP.mat')
load('tclass10.mat')

train_labels=grtruth25Bp1';
train_inputs=Training1';

test_labels=tclass25BP1';
test_inputs=Testing1';


max_iterations =1000;
error_threshold = 1e-5;
current_error = Inf;
iterations = 0;
hidden_nodes=16;
learning_rate=0.001;

input_weights = rand(hidden_nodes, size(train_inputs, 1)) * 0.1;
hidden_weights = rand(size(train_labels, 1), hidden_nodes) * 0.1;
b1 = rand(hidden_nodes, 1) * 0.1;
b2 = rand(size(train_labels, 1), 1) * 0.1;


while (current_error > error_threshold) && (iterations < max_iterations)
    % Forward pass
    hidden_layer = sigmoid(input_weights * train_inputs + b1);
    output_layer = sigmoid(hidden_weights * hidden_layer + b2);

    % Backpropagation
    delta_output = output_layer - train_labels;
    delta_hidden = hidden_weights' * delta_output .* sigmoidGradient(hidden_layer);

    % Update weights and biases
    hidden_weights = hidden_weights - learning_rate * delta_output * hidden_layer';
    input_weights = input_weights - learning_rate * delta_hidden * train_inputs';
    b2 = b2 - learning_rate * sum(delta_output, 2);
    b1 = b1 - learning_rate * sum(delta_hidden, 2);

    % Calculate error
    [~, predictions] = max(output_layer);
    u=mean(predictions == vec2ind(train_labels));
    current_error = mean(u).^2;
    
    iterations = iterations + 1;
    
end

% Test the network
hidden_layer = sigmoid(input_weights * test_inputs + b1);
output_layer = sigmoid(hidden_weights * hidden_layer + b2);

% Calculate the classification accuracy
[~, predictions] = max(output_layer);
accuracy1 = mean(predictions == vec2ind(test_labels));
fprintf('Accuracy: %.2f%%\n', accuracy1*100);

% Calculate error rate on testing set
error_rate = sum(predictions ~= tclass1) / length(tclass1);
fprintf('Error rate: %.2f%%\n', error_rate);



label=tclass1';
predc=predictions;
[confMat, Acc, Prec, Recl, Fscore, Specificity] = metrics(label, predc);
fprintf('Accuracy_TP: %.2f%%\n', Acc*100);
fprintf('Prec: %.2f%%\n', Prec*100);
fprintf('Recall: %.2f%%\n', Recl*100);
fprintf('Fscore: %.2f%%\n', Fscore*100);
fprintf('Specificity: %.2f%%\n', Specificity*100);
toc
confusionchart(label,predc);
%heatmap