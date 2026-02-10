clc;
clear all;
close all;

wname = 'db4';
level = 1;

% Directory containing folders with speech samples
main_folder = "E:\Testing";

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
features_delta = zeros(num_files, 14); % Delta MFCC features
features_dwt = zeros(num_files, 2); % DWT features
features_table = zeros(num_files, 30); % Combined features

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
        [mfcc_fea, delta, deltaDelta, loc] = mfcc(audioIn, fs);
        mfcc_features = mean(mfcc_fea, 1);
        delta_features = mean(delta, 1);
        
        % Apply DWT and extract features
        [C, L] = wavedec(audioIn, level, wname);
        cA4 = appcoef(C, L, wname, level);
        cD1 = detcoef(C, L, 1);
        energy = [rms(cA4), rms(cD1)];
        dwt_features = energy;
        
        % Save features in separate matrices
        features_mfcc(file_index,:) = mfcc_features;
        features_delta(file_index,:) = delta_features;
        features_dwt(file_index,:) = dwt_features;
        
        % Combine features into one matrix
        features_table(file_index, :) = [mfcc_features, delta_features, dwt_features];
        
        file_index = file_index + 1; % Increment file index
    end
end
