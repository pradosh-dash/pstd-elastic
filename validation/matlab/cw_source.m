function sig = cw_source(amp, f0, t_array, ramp_cycles, phase)
% CW_SOURCE  Continuous-wave signal per source point, [numel(amp) x Nt], with a raised-cosine ramp over
% the first ramp_cycles periods (the convention of createCWSignals). drive = amp .* sin(2 pi f0 t + phase).
ramp = ones(size(t_array));
n_ramp = find(t_array >= ramp_cycles / f0, 1);
if ~isempty(n_ramp) && n_ramp > 1
    ramp(1:n_ramp) = 0.5 * (1 - cos(pi * (0:n_ramp - 1) / (n_ramp - 1)));
end
if nargin < 5, phase = zeros(size(amp)); end
sig = amp(:) .* sin(2 * pi * f0 * t_array + phase(:)) .* ramp;
end
