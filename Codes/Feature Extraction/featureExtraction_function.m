clc;
clear all;
close all;

% Set folder path
folder_path = "F:\DataTimit\TIMIT_10_SPEAKERS\TIMIT _Dataset\10";

% Loop through all .wav files in folder
file_list = dir(fullfile(folder_path, '*.wav'));
for i = 1:length(file_list)
    % Load audio file
    [audioIn,fs]= audioread(fullfile(folder_path, file_list(i).name));
    % Apply preprocessing
    audioIn = audioIn(:,1); % Use only one channel
    audioIn = detrend(audioIn); % Remove DC component
    %sound(audioIn);
    plot(audioIn);
    
    % Extract MFCC features
    [mfcc_fea, delta, deltaDelta, loc] = mfcc(audioIn, fs);
    mfcc_features = mean(mfcc_fea, 1);
    
    % Save features in a table
    features_mfcc(i,:)=mfcc_features;
    %plot(audioIn);
   
end


