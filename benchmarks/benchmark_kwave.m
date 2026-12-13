function benchmark_kwave(sizes, out_file)
% BENCHMARK_KWAVE  Seconds per time step of k-Wave pstdElastic3D (MATLAB, CPU) on the problems of
% benchmarks/benchmark.py: water with a 6 mm bone slab, 'auto' layer outside the grid, single precision.
%
%   setenv('KWAVE_PATH', '/path/to/k-Wave'); benchmark_kwave([48 64 96 128], 'kwave_results.json')
addpath(getenv('KWAVE_PATH'));
steps = [20 120]; rows = {};
for n = sizes
    dx = 3e-4; z0 = floor(n / 3) + 1; z1 = z0 + max(2, round(6e-3 / dx)) - 1;
    medium.sound_speed_compression = 1500 * ones(n, n, n); medium.sound_speed_shear = zeros(n, n, n);
    medium.density = 1000 * ones(n, n, n); medium.alpha_coeff_compression = 0.0022 * ones(n, n, n);
    medium.alpha_coeff_shear = zeros(n, n, n);
    medium.sound_speed_compression(:, :, z0:z1) = 2800; medium.sound_speed_shear(:, :, z0:z1) = 1400;
    medium.density(:, :, z0:z1) = 1850; medium.alpha_coeff_compression(:, :, z0:z1) = 16;
    medium.alpha_coeff_shear(:, :, z0:z1) = 16;
    kgrid = kWaveGrid(n, dx, n, dx, n, dx); dt = 0.1 * dx / 2800;
    source.s_mask = zeros(n, n, n); source.s_mask(:, :, 2) = 1;
    sensor.mask = ones(n, n, n); sensor.record = {'p_max'};
    t = zeros(1, 2);
    for k = 1:2
        kgrid.setTime(steps(k), dt);
        sig = -1e5 * sin(2 * pi * 5e5 * kgrid.t_array);
        source.sxx = sig; source.syy = sig; source.szz = sig;
        tic; pstdElastic3D(kgrid, medium, source, sensor, 'PMLInside', false, 'PMLSize', 'auto', ...
            'PlotSim', false, 'DataCast', 'single'); t(k) = toc;
    end
    pml = getOptimalPMLSize([n n n]);
    rows{end + 1} = struct('n', n, 'grid_points_with_pml', prod(n + 2 * pml), ...
        's_per_step', (t(2) - t(1)) / (steps(2) - steps(1)), 'device', 'cpu', 'label', 'k-Wave MATLAB (CPU)');
    fprintf('%d^3: %.1f ms/step\n', n, 1e3 * rows{end}.s_per_step);
end
fid = fopen(out_file, 'w'); fprintf(fid, '%s', jsonencode(rows)); fclose(fid);
end
