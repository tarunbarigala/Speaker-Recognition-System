clc;
clear all;
close all;

% Directory containing folders with speech samples
main_folder = "F:\DataTimit\TIMIT_10_SPEAKERS\TIMIT _TRAINING";

% Get list of folders
subfolders = dir(main_folder);
subfolders = subfolders([subfolders.isdir]);
subfolders = subfolders(~ismember({subfolders.name}, {'.', '..'}));

% Initialize feature matrices
num_files = 0;
for folder_index = 1:numel(subfolders)
    current_folder = fullfile(main_folder, subfolders(folder_index).name);
    
    % Get list of speech samples in the current folder
    file_list = dir(fullfile(current_folder, '*.wav'));
    num_files = num_files + length(file_list);
end

features_mfcc = zeros(num_files, 14); % MFCC features

file_index = 1; % Index to keep track of file processing
% Loop through each subfolder
for folder_index = 1:numel(subfolders)
    current_folder = fullfile(main_folder, subfolders(folder_index).name);
    
    % Get list of speech samples in the current folder
    file_list = dir(fullfile(current_folder, '*.wav'));
    
    % Loop through each audio file
    for i = 1:length(file_list)
        % Load audio file
        [audioIn, fs] = audioread(fullfile(current_folder, file_list(i).name));
        
        % Apply preprocessing
        audioIn = audioIn(:, 1); % Use only one channel
        audioIn = detrend(audioIn); % Remove DC component
        
        % Extract MFCC features
        [mfcc_fea, delta, ~, ~] = mfcc(audioIn, fs);
        mfcc_features = mean(mfcc_fea, 1);
        
        
        % Store features
        features_mfcc(file_index, :) = mfcc_features;
        
        file_index = file_index + 1; % Increment file index
    end
end
