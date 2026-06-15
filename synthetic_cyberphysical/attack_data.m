%% attack_data.m
%  Injects cyber-physical attacks into the normal IEEE 9-bus dataset.
%
%  Reads : ieee9_physical_normal.csv   (from normal_data.m, 4500 samples)
%  Output: ieee9_physical_attacked.csv
%
%  Attack ratio target: ~20% (realistic for academic simulation study)
%    6 attacks × 3 events × avg 55 samples = ~990 attack samples
%    ~3510 normal samples
%    Attack ratio ≈ 22%
%
%  Note on simulation fidelity (acknowledged limitations):
%    - Attacks are injected as measurement-level perturbations, not by
%      modifying the power system topology and re-running power flow.
%      This is standard practice in academic simulation studies and is
%      acknowledged in the thesis limitations section.
%    - Attack placement is random (not adversarially context-aware).
%      Random placement is conservative — it tests the IDS against attacks
%      at arbitrary operating points rather than adversarially chosen ones.

clear; clc;

Ta = readtable("ieee9_physical_normal.csv");
N  = height(Ta);

fprintf("Dataset: %d samples\n", N);
if N < 3000
    error("Need at least 3000 samples. Run normal_data.m with Tsec=900 first.");
end

rng(42);

nonFeatureCols = ["label", "attack_type", "sample_id", "timestamp"];
featureCols    = setdiff(string(Ta.Properties.VariableNames), ...
                         nonFeatureCols, 'stable');
isNum          = varfun(@isnumeric, Ta(:, featureCols), 'OutputFormat', 'uniform');
featureCols    = featureCols(isNum);

% ── Attack configuration ──────────────────────────────────────────────────────
attack_names      = ["FDI_M", "FDI_S", "Replay", "DoS", "LAA", "Topology"];
events_per_attack = 3;    % REDUCED from 8 → keeps attack ratio ~22%
win_min           = 40;
win_max           = 70;

expected_atk = length(attack_names) * events_per_attack * round((win_min+win_max)/2);
fprintf("Expected attack samples : ~%d  (%.0f%%)\n", ...
        expected_atk, 100*expected_atk/N);
fprintf("Expected normal samples : ~%d  (%.0f%%)\n\n", ...
        N-expected_atk, 100*(N-expected_atk)/N);

for a = 1:length(attack_names)

    atk       = attack_names(a);
    ev        = 0;
    tries     = 0;
    max_tries = events_per_attack * 30;

    while ev < events_per_attack && tries < max_tries
        tries = tries + 1;

        win       = randi([win_min, win_max]);
        start_idx = randi([10, N - win - 10]);
        end_idx   = start_idx + win - 1;
        idx       = start_idx : end_idx;

        if any(Ta.label(idx) == 1)
            continue;
        end

        ev = ev + 1;
        Ta.label(idx)       = 1;
        Ta.attack_type(idx) = repmat({char(atk)}, numel(idx), 1);

        switch atk

            case "FDI_M"
                % Strong FDI: voltage magnitude + angle shift at 2 mid-network buses
                buses = randi([4, 8], 1, 2);
                for b = buses
                    Ta.("V"+b)(idx)  = Ta.("V"+b)(idx)  .* (1.015 + 0.003*randn());
                    Ta.("TH"+b)(idx) = Ta.("TH"+b)(idx) + 1.2 + 0.2*randn();
                end

            case "FDI_S"
                % Stealth FDI: small perturbation to evade residual checks
                buses = randi([4, 9], 1, 2);
                for b = buses
                    Ta.("V"+b)(idx)  = Ta.("V"+b)(idx)  .* (1.008 + 0.002*randn());
                    Ta.("TH"+b)(idx) = Ta.("TH"+b)(idx) + 0.4 + 0.05*randn();
                end

            case "Replay"
                % Replay earlier window with small drift and noise
                replay_len  = length(idx);
                replay_from = max(1, start_idx - replay_len);
                replay_to   = min(N, replay_from + replay_len - 1);
                actual_len  = replay_to - replay_from + 1;
                target_idx  = idx(1:actual_len);

                replay_data = Ta{replay_from:replay_to, featureCols};
                drift = linspace(0, 0.002, actual_len)';
                noise = 0.002 * randn(actual_len, length(featureCols));
                Ta{target_idx, featureCols} = replay_data + drift + noise;

            case "DoS"
                % Freeze measurements — value carries forward with tiny jitter
                for i = idx
                    if i > 1
                        Ta{i, featureCols} = Ta{i-1, featureCols} ...
                            + 0.001 * randn(1, length(featureCols));
                    end
                end

            case "LAA"
                % Load-altering: inflate demand + propagate to generators
                factor           = 1.08 + 0.03 * randn();
                Ta.Pd_total(idx) = Ta.Pd_total(idx) * factor;
                for g = 1:3
                    Ta.("Pg"+g)(idx) = Ta.("Pg"+g)(idx) * (1 + 0.05*randn());
                end

            case "Topology"
                % Manipulate branch power flow readings
                lines = randi([3, 8], 1, 2);
                for l = lines
                    Ta.("Pf"+l)(idx) = Ta.("Pf"+l)(idx) .* (0.5 + 0.2*rand());
                end
        end
    end

    n_labelled = sum(strcmp(Ta.attack_type, char(atk)));
    fprintf("  %-12s: %d events, %d samples\n", char(atk), ev, n_labelled);
end

writetable(Ta, "ieee9_physical_attacked.csv");

n_atk = sum(Ta.label == 1);
n_nrm = sum(Ta.label == 0);
fprintf("\nSaved : ieee9_physical_attacked.csv\n");
fprintf("Total  : %d\n", N);
fprintf("Attack : %d  (%.1f%%)\n", n_atk, 100*n_atk/N);
fprintf("Normal : %d  (%.1f%%)\n\n", n_nrm, 100*n_nrm/N);
disp(groupcounts(Ta.attack_type));
