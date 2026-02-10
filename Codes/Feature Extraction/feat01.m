clc;
clear all;
close all;

%
[audioIn,fs]= audioread("F:\DataTimit\TIMIT_10_SPEAKERS\TIMIT _TRAINING\01\SA2.WAV");
%[audioIn,fs]= audioread("F:\DataTimit\NIT SPEECH SAMPLES\TRAIN DATA SET100%\fajw0\1.wav");
sound(audioIn);
% Apply preprocessing
audioIn = audioIn(:,1); % Use only one channel
audioIn = detrend(audioIn); % Remove DC component

% Extract MFCC features

[mfcc_fea, delta, deltaDelta, loc] = mfcc(audioIn, fs);
mfcc_features = mean(mfcc_fea, 1);
plot(audioIn);
%sound(audioIn);


  

