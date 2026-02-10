function melFilters = TriFilterBankexecuted(Fs, frameLength, numFilters)

    % Initialization
    lowFreq = 300; % Lower frequency for calculation of mel frequency filter bank
    highFreq = 8000; % Upper frequency for calculation of mel frequency filter bank
    noOfCoeffs = numFilters; % Number of Mel-Filter banks to create
   
    % Pre-processing for Mel filter bank creation
    lowMel = 2595 * log10(1 + (lowFreq / 700));
    highMel = 2595 * log10(1 + (highFreq / 700));
    melPoints = linspace(lowMel, highMel, numFilters + 2);
    hMatrix = zeros(numFilters, frameLength); % Initialize filter bank matrix
   
    % Generate Mel filter bank
    for m = 1:numFilters
        for k = 1:frameLength
            if k < melPoints(m) || k >= melPoints(m + 2)
                hMatrix(m, k) = 0;
            elseif k >= melPoints(m) && k < melPoints(m + 1)
                hMatrix(m, k) = (k - melPoints(m)) / (melPoints(m + 1) - melPoints(m));
            elseif k >= melPoints(m + 1) && k < melPoints(m + 2)
                hMatrix(m, k) = (melPoints(m + 2) - k) / (melPoints(m + 2) - melPoints(m + 1));
            end
        end
    end
   
    % Assign melFilters output
    melFilters = hMatrix;

end