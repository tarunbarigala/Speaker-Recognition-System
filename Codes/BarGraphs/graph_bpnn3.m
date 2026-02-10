clc;
clear all;
close all;

x = [1,2,3];
y1 = [93.40,92.80,92.60];
y2 = [67,64,63];
y3 = [67,64,63];
y4 = [96.33,96.00,95.89];

figure
bar(x, [y1; y2;y3;y4]', 'grouped', 'barWidth', 0.6) % Decrease the bar width here
xticklabels({'KNN','RF','SVM'}) % set the x-axis labels
legend('Accuracy', 'Precision', 'Recall (or) Sensitivity', 'Specificity')
legend('FontSize', 8);  % Adjust the font size of the legend
ylim([0 100]);
