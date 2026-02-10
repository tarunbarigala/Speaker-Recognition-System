clc;
clear all;
close all;

% Step 1: Load Audio File
%[y, Fs] = audioread("C:\Users\dasar\OneDrive\Desktop\Project speech\Harish speech.wav");
[y, Fs] = audioread("E:\Matlab\Matlab1\bin\programs\Audio20\P501_C_chinese_f1_FB_48k.wav");
%[y, Fs] = audioread("F:\DataTimit\TIMIT_10_SPEAKERS\TIMIT _TRAINING\1\SA1.WAV");

%sound(y,Fs);
% Step 2: Pre-emphasis
pre_emphasized_signal = filter([1, -0.97], 1, y);

% Step 3: Frame Blocking
frame_duration = 0.025; % 25 milliseconds
frame_length = round(frame_duration * Fs);
overlap_duration = 0.01; % 10 milliseconds overlap
overlap_length = round(overlap_duration * Fs);
num_frames = floor((length(pre_emphasized_signal) - overlap_length) / (frame_length - overlap_length));
frames = zeros(frame_length, num_frames);
for i = 1:num_frames
    start_idx = (i - 1) * (frame_length - overlap_length) + 1;
    end_idx = start_idx + frame_length - 1;
    frames(:, i) = pre_emphasized_signal(start_idx:end_idx);
end

% Step 4: Windowing
window = hamming(frame_length); % Hamming window
windowed_frames = frames .* repmat(window, 1, num_frames);

% Step 5: Fourier Transform
magnitude_spectrum = abs(fft(windowed_frames));

% Step 6: Mel Filtering
num_filters = 26; % Number of Mel filters
mel_filters = TriFilterBankexecuted(Fs, frame_length, num_filters);
filtered_spectrum = mel_filters * magnitude_spectrum;

% Step 7: Log Compression
log_compressed_spectrum = log(filtered_spectrum + eps);

% Step 8: Discrete Cosine Transform (DCT)
num_coefficients = 14; % Number of MFCC coefficients
mfccs = dct(log_compressed_spectrum(2:num_coefficients + 1, :));

% Step 9: Feature Vector
mfccs = mfccs'; % Transpose for feature vector (rows as features, columns as samples)
mfcc_features=mean(mfccs,1);
feature_vector = mfccs(:); % Convert to a feature vector


