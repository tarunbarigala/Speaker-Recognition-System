clc
clear all
close all

% Define data
x = 1:5;
y = [93.40, 92.80, 92.30, 96.00, 98.00];
methods = {'KNN', 'RF', 'SVM', 'BPNN', 'BPNN-HHO'}; % Method names

% Create bar graph
bar(x, y)

% Add labels
title('Comparison of Accuracy');
xlabel('Methods');
ylabel('Accuracy (%)');
xticklabels(methods); % set the x-axis labels to method names

% Iterate over each method to add legend
for i = 1:numel(x)
    if i == 1
        legend(methods{i});
    else
        legend(methods{i}, 'Location', 'best');
    end
end

% Add data labels
for i = 1:numel(x)
    text(x(i), y(i)+2, [sprintf('%.2f', y(i)) '%'], 'HorizontalAlignment', 'center');
end
