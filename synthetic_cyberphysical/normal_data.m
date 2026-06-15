%% normal_data.m
%  Generates IEEE 9-bus normal operating data using MATPOWER.
%  Output: ieee9_physical_normal.csv
%
%  Tsec = 900 seconds → 4500 samples at 5 Hz
%  This gives enough room for 6 attack types × 8 events × 60 samples = 2880
%  attack samples while keeping ~36% normal ratio.

clear; clc;
define_constants;

mpc0 = loadcase('case9');

Fs   = 5;           % sampling frequency (Hz)
Tsec = 900;         % INCREASED from 300 → 900 seconds = 4500 samples
N    = Fs * Tsec;
dt   = 1 / Fs;

rng(42);

n_buses    = size(mpc0.bus, 1);
n_branches = size(mpc0.branch, 1);
n_gens     = size(mpc0.gen, 1);
n_cols     = 2 + n_buses + n_buses + n_branches + n_gens + 3;

rows     = zeros(N, n_cols);
valid_k  = 0;
prev_scale = 1.0;

for k = 1:N
    t   = (k - 1) * dt;
    mpc = mpc0;

    scale      = prev_scale + 0.01 * randn();
    scale      = max(0.90, min(1.10, scale));
    prev_scale = scale;

    mpc.bus(:, PD) = mpc0.bus(:, PD) * scale;
    mpc.bus(:, QD) = mpc0.bus(:, QD) * scale;

    results = runpf(mpc, mpoption('verbose', 0, 'out.all', 0));
    if ~results.success
        continue;
    end

    V  = results.bus(:, VM)    + 0.001 * randn(n_buses, 1);
    TH = results.bus(:, VA)    + 0.05  * randn(n_buses, 1);
    Pg = results.gen(:, PG)    + 0.01  * randn(n_gens, 1);
    Pf = results.branch(:, PF) + 0.02  * randn(n_branches, 1);

    Ploss    = sum(results.branch(:, PF) + results.branch(:, PT));
    Pd_total = sum(results.bus(:, PD));
    Pg_total = sum(Pg);

    valid_k = valid_k + 1;
    rows(valid_k, :) = [k, t, V', TH', Pf', Pg', Pd_total, Pg_total, Ploss];
end

rows = rows(1:valid_k, :);

colnames = ["sample_id", "timestamp"];
for i = 1:n_buses;    colnames(end+1) = "V"  + string(i); end
for i = 1:n_buses;    colnames(end+1) = "TH" + string(i); end
for i = 1:n_branches; colnames(end+1) = "Pf" + string(i); end
for i = 1:n_gens;     colnames(end+1) = "Pg" + string(i); end
colnames(end+1) = "Pd_total";
colnames(end+1) = "Pg_total";
colnames(end+1) = "Ploss";

assert(size(rows,2) == length(colnames), "Column mismatch");

T             = array2table(rows, 'VariableNames', colnames);
T.label       = zeros(height(T), 1);
T.attack_type = repmat("Normal", height(T), 1);

writetable(T, "ieee9_physical_normal.csv");

fprintf("Saved: ieee9_physical_normal.csv\n");
fprintf("Total samples: %d\n", height(T));
