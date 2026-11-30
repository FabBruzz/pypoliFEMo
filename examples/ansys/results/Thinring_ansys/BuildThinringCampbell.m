% Build dimensional Campbell plot plus dimensionless rotating-frame
% comparisons using the thin-ring equations (6.3)--(6.6).
sourceFile = fullfile(fileparts(mfilename('fullpath')), ...
    'Thinring_NL_Campbell_frequencies.csv');
outputDir = fileparts(sourceFile);
pythonSourceFile = fullfile(fileparts(outputDir), 'Thinring_pypolifemo', ...
    'Thinring_pypolifemo_NL_Campbell_frequencies.csv');

raw = readtable(sourceFile);
rawPython = readtable(pythonSourceFile);
speeds = unique(raw.spin_rpm, 'stable');
modes = unique(raw.mode, 'stable');
frequency = nan(numel(modes), numel(speeds));

for iSpeed = 1:numel(speeds)
    for iMode = 1:numel(modes)
        match = raw.spin_rpm == speeds(iSpeed) & raw.mode == modes(iMode);
        frequency(iMode, iSpeed) = raw.freq_abs_hz(find(match, 1, 'first'));
    end
end

speedNames = matlab.lang.makeValidName(compose('rpm_%g', speeds));
wideTable = array2table([modes, frequency], ...
    'VariableNames', [{'mode'}, cellstr(speedNames')]);
writetable(wideTable, fullfile(outputDir, ...
    'Thinring_Campbell_frequencies_by_speed.csv'));

figure('Visible', 'off', 'Position', [100, 100, 1200, 720], 'Color', 'w');
plot(speeds, frequency', 'LineWidth', 1.0);
grid on;
box on;
xlabel('Spin speed (rpm)');
ylabel('Frequency magnitude (Hz)');
title('Thin ring Campbell diagram');
xlim([min(speeds), max(speeds)]);
exportgraphics(gcf, fullfile(outputDir, 'Thinring_Campbell.png'), ...
    'Resolution', 200);
close(gcf);

% ANSYS and pypolifemo branch numbers differ after the six weak-foundation
% modes.  Each family therefore carries its own verified branch pair.
inPlane = struct('nodalDiameters', {2, 3, 4}, ...
    'ansysModePair', {[9, 10], [13, 14], [17, 18]}, ...
    'pythonModePair', {[7, 8], [11, 12], [13, 14]});
outOfPlane = struct('nodalDiameters', {2, 3}, ...
    'ansysModePair', {[7, 8], [11, 12]}, ...
    'pythonModePair', {[9, 10], []});

for iFamily = 1:numel(inPlane)
    n = inPlane(iFamily).nodalDiameters;
    ansysModePair = inPlane(iFamily).ansysModePair;
    pythonModePair = inPlane(iFamily).pythonModePair;
    [~, ansysOmega0] = rotatingFrameFrequency(raw, speeds, ansysModePair);
    omegaSpinStar = spinSpeed(raw, speeds) / mean(ansysOmega0);
    pythonSpeeds = unique(rawPython.spin_rpm, 'stable');
    [pythonOmegaStar, pythonOmega0] = rotatingFrameFrequency( ...
        rawPython, pythonSpeeds, pythonModePair);
    pythonOmegaSpinStar = spinSpeed(rawPython, pythonSpeeds) / ...
        mean(pythonOmega0);
    analytical = abs(2 * n * omegaSpinStar / (1 + n^2) + ...
        [-1; 1] .* sqrt(1 + omegaSpinStar.^2 * n^2 * ...
        (1 - n^2)^2 / (1 + n^2)^2));                % eq. 6.5 magnitudes
    [ansysFrequency, ansysTrackedModes] = trackModePairByAnalytical( ...
        frequency, modes, analytical, ansysOmega0);
    omegaStar = 2 * pi * ansysFrequency ./ ansysOmega0;
    plotDimensionlessComparison(outputDir, omegaSpinStar, omegaStar, ...
        analytical, pythonOmegaSpinStar, pythonOmegaStar, ansysModePair, ansysTrackedModes, pythonModePair, ...
        sprintf('In-plane n = %d', n), ...
        sprintf('Thinring_InPlane_n%d_rotating_frame_analytical_sorted.png', n));
end

for iFamily = 1:numel(outOfPlane)
    m = outOfPlane(iFamily).nodalDiameters;
    ansysModePair = outOfPlane(iFamily).ansysModePair;
    pythonModePair = outOfPlane(iFamily).pythonModePair;
    [~, ansysOmega0] = rotatingFrameFrequency(raw, speeds, ansysModePair);
    omegaSpinStar = spinSpeed(raw, speeds) / mean(ansysOmega0);
    if isempty(pythonModePair)
        pythonOmegaStar = [];
        pythonOmegaSpinStar = [];
    else
        pythonSpeeds = unique(rawPython.spin_rpm, 'stable');
        [pythonOmegaStar, pythonOmega0] = rotatingFrameFrequency( ...
            rawPython, pythonSpeeds, pythonModePair);
        pythonOmegaSpinStar = spinSpeed(rawPython, pythonSpeeds) / ...
            mean(pythonOmega0);
    end
    analytical = repmat(sqrt(1 + (m * omegaSpinStar).^2), 2, 1); % eq. 6.6
    [ansysFrequency, ansysTrackedModes] = trackModePairByAnalytical( ...
        frequency, modes, analytical, ansysOmega0);
    omegaStar = 2 * pi * ansysFrequency ./ ansysOmega0;
    plotDimensionlessComparison(outputDir, omegaSpinStar, omegaStar, ...
        analytical, pythonOmegaSpinStar, pythonOmegaStar, ansysModePair, ansysTrackedModes, pythonModePair, ...
        sprintf('Out-of-plane m = %d', m), ...
        sprintf('Thinring_OutOfPlane_m%d_rotating_frame_analytical_sorted.png', m));
end

function omega = spinSpeed(raw, speeds)
    omega = nan(1, numel(speeds));
    for iSpeed = 1:numel(speeds)
        match = raw.spin_rpm == speeds(iSpeed);
        omega(iSpeed) = raw.spin_rad_s(find(match, 1, 'first'));
    end
end

function [omegaStar, omega0] = rotatingFrameFrequency(raw, speeds, modePair)
% Normalize every ANSYS branch by its own lowest-speed natural frequency.
% The first CSV speed is 0.1 rad/s (0.955 rpm), rather than exact zero.
    omegaStar = nan(numel(modePair), numel(speeds));
    omega0 = nan(numel(modePair), 1);
    for iBranch = 1:numel(modePair)
        for iSpeed = 1:numel(speeds)
            match = raw.spin_rpm == speeds(iSpeed) & ...
                raw.mode == modePair(iBranch);
            frequencyHz = raw.freq_abs_hz(find(match, 1, 'first'));
            if iSpeed == 1
                omega0(iBranch) = 2 * pi * frequencyHz;
            end
            omegaStar(iBranch, iSpeed) = 2 * pi * frequencyHz / omega0(iBranch);
        end
    end
end

function [trackedFrequency, trackedModes] = trackModePairByAnalytical( ...
    frequency, modes, analytical, omega0)
% At each speed, assign distinct ANSYS modes to the two known analytical
% branches by minimum frequency error.  This deliberately uses thin-ring
% theory as the branch label rather than continuity through a crossing.
    count = size(frequency, 2);
    trackedFrequency = nan(2, count);
    trackedModes = nan(2, count);
    referenceHz = omega0 / (2 * pi);
    for iSpeed = 1:count
        prediction = analytical(:, iSpeed) .* referenceHz;
        candidates = frequency(:, iSpeed);
        cost = abs(candidates - prediction(1))' + abs(candidates - prediction(2));
        cost(1:size(cost, 1)+1:end) = inf;
        [~, linearIndex] = min(cost(:));
        [first, second] = ind2sub(size(cost), linearIndex);
        trackedFrequency(:, iSpeed) = candidates([first; second]);
        trackedModes(:, iSpeed) = modes([first; second]);
    end
end

function plotDimensionlessComparison(outputDir, omegaSpinStar, omegaStar, ...
    analytical, pythonOmegaSpinStar, pythonOmegaStar, ansysModePair, ansysTrackedModes, pythonModePair, familyName, fileName)
    figure('Visible', 'off', 'Position', [100, 100, 1000, 680], 'Color', 'w');
    hold on;
    plot(omegaSpinStar, analytical(1, :), 'k-', 'LineWidth', 1.5, ...
        'DisplayName', 'Analytical backward');
    plot(omegaSpinStar, analytical(2, :), 'k--', 'LineWidth', 1.5, ...
        'DisplayName', 'Analytical forward');
    plot(omegaSpinStar, omegaStar(1, :), 'o', 'MarkerSize', 4, ...
        'DisplayName', sprintf('ANSYS analytical assignment from mode %d', ansysModePair(1)));
    plot(omegaSpinStar, omegaStar(2, :), 's', 'MarkerSize', 4, ...
        'DisplayName', sprintf('ANSYS analytical assignment from mode %d', ansysModePair(2)));
    if ~isempty(pythonModePair)
        plot(pythonOmegaSpinStar, pythonOmegaStar(1, :), 'x', ...
            'MarkerSize', 5, 'LineWidth', 1.0, ...
            'DisplayName', sprintf('pypolifemo mode %d', pythonModePair(1)));
        plot(pythonOmegaSpinStar, pythonOmegaStar(2, :), 'x', ...
            'MarkerSize', 5, 'LineWidth', 1.0, ...
            'DisplayName', sprintf('pypolifemo mode %d', pythonModePair(2)));
    end
    grid on;
    box on;
    xlabel('\Omega / \omega_0');
    ylabel('\omega / \omega_0');
    title(sprintf('%s: rotating-frame dimensionless comparison', familyName));
    legend('Location', 'best');
    trackTable = table(omegaSpinStar(:), ansysTrackedModes(1, :)', ...
        ansysTrackedModes(2, :)', 'VariableNames', ...
        {'omega_over_omega0', 'tracked_mode_1', 'tracked_mode_2'});
    writetable(trackTable, fullfile(outputDir, ...
        [erase(fileName, '.png'), '_analytical_assignment.csv']));
    exportgraphics(gcf, fullfile(outputDir, fileName), 'Resolution', 200);
    close(gcf);
end
