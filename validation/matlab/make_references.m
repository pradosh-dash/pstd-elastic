function make_references(out_dir)
% MAKE_REFERENCES  Reference outputs from k-Wave 1.3 (MATLAB) for the pstd-elastic test suite.
%
%   setenv('KWAVE_PATH', '/path/to/k-Wave'); make_references('../../tests/data')
%
% Each case stores its inputs (medium, source, time step) and the k-Wave outputs in one .mat file, so the
% Python tests rebuild the same simulation and compare. All runs use 'DataCast', 'single'.
addpath(getenv('KWAVE_PATH'));
if ~isfolder(out_dir), mkdir(out_dir); end
rng(7);
case_smooth(out_dir);
case_2d_plate(out_dir);
case_2d_burst_inside(out_dir);
case_3d_shell(out_dir);
fprintf('references written to %s\n', out_dir);
end


function case_smooth(out_dir)
a2 = rand(31, 40); a3 = rand(17, 20, 23);
s2 = smooth(a2, true); s3 = smooth(a3, true);
save(fullfile(out_dir, 'ref_smooth.mat'), 'a2', 'a3', 's2', 's3', '-v7');
end


function m = bone_medium(bone, cp_b, cs_b, rho_b, a_b)
% water everywhere, bone properties where bone > 0 (bone may be fractional after smoothing)
m.cp = 1500 + (cp_b - 1500) * bone;
m.cs = cs_b * bone;
m.rho = 1000 + (rho_b - 1000) * bone;
m.ap = 0.0022 + (a_b - 0.0022) * bone;    % dB/(MHz^2 cm)
m.as = a_b * bone;
end


function sd = run2d(kgrid, m, smask, sig, sensor, args)
medium.sound_speed_compression = m.cp; medium.sound_speed_shear = m.cs; medium.density = m.rho;
medium.alpha_coeff_compression = m.ap; medium.alpha_coeff_shear = m.as;
source.s_mask = smask; source.sxx = sig; source.syy = sig;
sd = pstdElastic2D(kgrid, medium, source, sensor, args{:});
end


function sd = run3d(kgrid, m, smask, sig, sensor, args)
medium.sound_speed_compression = m.cp; medium.sound_speed_shear = m.cs; medium.density = m.rho;
medium.alpha_coeff_compression = m.ap; medium.alpha_coeff_shear = m.as;
source.s_mask = smask; source.sxx = sig; source.syy = sig; source.szz = sig;
sd = pstdElastic3D(kgrid, medium, source, sensor, args{:});
end


function case_2d_plate(out_dir)
% 6 mm cortical plate tilted by 25 deg, steered CW line source, layer outside the grid ('auto' size)
Nx = 128; Ny = 96; dx = 0.25e-3; f0 = 0.5e6;
[X, Y] = ndgrid(((1:Nx) - Nx / 2) * dx, ((1:Ny) - 1) * dx);
th = 25 * pi / 180; d = (Y - 12e-3) * cos(th) - X * sin(th);
bone = double(abs(d) <= 3e-3);
m = bone_medium(bone, 2800, 1400, 1850, 16);
kgrid = kWaveGrid(Nx, dx, Ny, dx);
dt = 0.1 * dx / max(m.cp(:)); period = round(1 / (f0 * dt)); record_periods = 5;
Nt = round(sqrt(kgrid.x_size^2 + kgrid.y_size^2) / 1500 / dt) + record_periods * period;
kgrid.setTime(Nt, dt);
smask = zeros(Nx, Ny); smask(20:108, 3) = 1;
xs = X(smask > 0); amp = 1e5 * ones(size(xs)); phase = -2 * pi * f0 * xs * sin(20 * pi / 180) / 1500;
sig = -cw_source(amp, f0, kgrid.t_array, 4, phase);
rec_start = Nt - record_periods * period + 1;           % 1-based
args = {'PMLInside', false, 'PMLSize', 'auto', 'PMLAlpha', 2, 'PlotSim', false, 'DataCast', 'single'};
sensor.mask = ones(Nx, Ny); sensor.record = {'p_max', 'u_max'}; sensor.record_start_index = rec_start;
tic; sd = run2d(kgrid, m, smask, sig, sensor, args); t_run = toc;
p_max = gather(reshape(sd.p_max, Nx, Ny)); ux_max = gather(reshape(sd.ux_max, Nx, Ny));
uy_max = gather(reshape(sd.uy_max, Nx, Ny));
clear sensor; pts = zeros(Nx, Ny); pts(64, [20 40 60 80]) = 1; pts(30, 70) = 1; pts(100, 70) = 1;
sensor.mask = pts; sensor.record = {'p'};
sd2 = run2d(kgrid, m, smask, sig, sensor, args); p_series = gather(sd2.p);
pml_size = getOptimalPMLSize([Nx, Ny]);
save(fullfile(out_dir, 'ref_2d_plate.mat'), 'm', 'dx', 'dt', 'Nt', 'f0', 'smask', 'amp', 'phase', ...
    'rec_start', 'p_max', 'ux_max', 'uy_max', 'pts', 'p_series', 'pml_size', 't_run', '-v7');
end


function case_2d_burst_inside(out_dir)
% heterogeneous smoothed medium with a shear disk, per-point delayed tone bursts, layer inside the grid
Nx = 96; Ny = 96; dx = 0.2e-3; f0 = 0.6e6;
[X, Y] = ndgrid(((1:Nx) - Nx / 2) * dx, ((1:Ny) - Ny / 2) * dx);
bone = double(hypot(X - 1e-3, Y - 2e-3) < 4e-3);
bone = max(min(smooth(bone, true), 1), 0);
m = bone_medium(bone, 2600, 1200, 1700, 8);
m.cs(m.cs < 600) = 0; m.as(m.cs == 0) = 0;
m.cp = m.cp .* (1 + 0.02 * smooth(randn(Nx, Ny), true));
kgrid = kWaveGrid(Nx, dx, Ny, dx);
dt = 0.1 * dx / max(m.cp(:)); Nt = 1400; kgrid.setTime(Nt, dt);
smask = zeros(Nx, Ny); smask(30:66, 22) = 1; n = nnz(smask);
burst = toneBurst(1 / dt, f0, 3);
sig = zeros(n, Nt);
for i = 1:n
    k0 = 1 + round(3 * abs(i - (n + 1) / 2));            % focusing-like delays in steps
    sig(i, k0:k0 + numel(burst) - 1) = 2e4 * burst;
end
args = {'PMLInside', true, 'PMLSize', 16, 'PMLAlpha', 2, 'PlotSim', false, 'DataCast', 'single'};
pts = zeros(Nx, Ny); pts(48, [40 55 70]) = 1; pts([25 70], 60) = 1;
sensor.mask = pts; sensor.record = {'p'};
sd = run2d(kgrid, m, smask, sig, sensor, args); p_series = gather(sd.p);
clear sensor; sensor.mask = ones(Nx, Ny); sensor.record = {'p_max'};
sd2 = run2d(kgrid, m, smask, sig, sensor, args); p_max = gather(reshape(sd2.p_max, Nx, Ny));
save(fullfile(out_dir, 'ref_2d_burst_inside.mat'), 'm', 'dx', 'dt', 'Nt', 'smask', 'sig', 'pts', ...
    'p_series', 'p_max', '-v7');
end


function case_3d_shell(out_dir)
% curved bone shell (smoothed), plane CW source, layer outside ('auto'), plus a shared tone burst
Nx = 40; Ny = 36; Nz = 48; dx = 0.3e-3; f0 = 0.5e6;
[X, Y, Z] = ndgrid(((1:Nx) - Nx / 2) * dx, ((1:Ny) - Ny / 2) * dx, ((1:Nz) - 1) * dx);
r = sqrt(X.^2 + Y.^2 + (Z - 40e-3).^2);
bone = double(r < 33e-3 & r > 29e-3);
bone = max(min(smooth(bone, true), 1), 0);
m = bone_medium(bone, 2800, 1400, 1850, 16);
m.cs(m.cs < 700) = 0; m.as(m.cs == 0) = 0;
kgrid = kWaveGrid(Nx, dx, Ny, dx, Nz, dx);
dt = 0.1 * dx / max(m.cp(:)); period = round(1 / (f0 * dt)); record_periods = 3;
Nt = round(Nz * dx / 1500 / dt) + 4 * period + record_periods * period; kgrid.setTime(Nt, dt);
smask = zeros(Nx, Ny, Nz); smask(:, :, 2) = 1;
amp = 1e5 * ones(nnz(smask), 1);
sig = -cw_source(amp, f0, kgrid.t_array, 4);
rec_start = Nt - record_periods * period + 1;
args = {'PMLInside', false, 'PMLSize', 'auto', 'PMLAlpha', 2, 'PlotSim', false, 'DataCast', 'single'};
sensor.mask = ones(Nx, Ny, Nz); sensor.record = {'p_max', 'u_max'}; sensor.record_start_index = rec_start;
tic; sd = run3d(kgrid, m, smask, sig, sensor, args); t_run = toc;
p_max = gather(reshape(sd.p_max, Nx, Ny, Nz)); ux_max = gather(reshape(sd.ux_max, Nx, Ny, Nz));
uz_max = gather(reshape(sd.uz_max, Nx, Ny, Nz));
% shared waveform (one row): k-Wave scales it once, with the speed at the first source point
burst = -3e4 * toneBurst(1 / dt, f0, 2);
clear sensor; pts = zeros(Nx, Ny, Nz); pts(20, 18, [10 25 40]) = 1; pts(8, 18, 40) = 1;
sensor.mask = pts; sensor.record = {'p'};
sd2 = run3d(kgrid, m, smask, burst, sensor, args); p_series = gather(sd2.p);
pml_size = getOptimalPMLSize([Nx, Ny, Nz]);
save(fullfile(out_dir, 'ref_3d_shell.mat'), 'm', 'dx', 'dt', 'Nt', 'f0', 'smask', 'amp', 'rec_start', ...
    'p_max', 'ux_max', 'uz_max', 'burst', 'pts', 'p_series', 'pml_size', 't_run', '-v7');
end
