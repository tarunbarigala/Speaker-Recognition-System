clc;
clear all;
close all;

x = [1,2];
y1 = [97.33,86.67,86.67,98.52];
y2 = [98,90,90,98.8];

figure
bar(x, [y1; y2]', 'grouped', 'barWidth', 0.6) % Decrease the bar width here
xticklabels({'MFCC-BPNN','MFCC-BPNN-HHO'}) % set the x-axis labels
legend('Accuracy', 'Precision', 'Recall (or) Sensitivity', 'Specificity')
legend('FontSize', 8);  % Adjust the font size of the legend
ylim([0 100]);
