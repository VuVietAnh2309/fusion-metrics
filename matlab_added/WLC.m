function res = WLC(A, B, F, ir, epsv)
% Weber-inspired local contrast of the fused image around the hottest infrared targets.
% C. Wang, Y. Xie, X. Li, "WLC: Weber-Inspired Local Contrast Metric for Low-Altitude Image
% Fusion", arXiv:2512.15211 (preprint; Eqs. 13-16). EXPERIMENTAL: the paper publishes no code,
% so this file is the reference written for fusion-metrics. Choices the paper leaves open:
%   - the infrared source is A by default (ir = 'A' or 'B');
%   - the 98th percentile is MATLAB/Octave prctile (piecewise linear, p_k = (k - 0.5) / n);
%   - target mask: IR >= percentile (Eq. 13);
%   - the 5x5 structuring element is a square, ones(5); pixels outside the image count as 0;
%   - intensities on the 0..255 scale, epsilon = 1e-6 (Eq. 16 only says "a minimal constant");
%   - NaN when the background ring is empty (e.g. a constant infrared image).
% Higher is better: the fused image keeps the targets brighter than their surroundings.
if nargin < 4 || isempty(ir), ir = 'A'; end
if nargin < 5 || isempty(epsv), epsv = 1e-6; end
if strcmp(ir, 'A'), I = double(A); else, I = double(B); end
F = double(F);
T = prctile(I(:), 98);
Mobj = I >= T;
Mbg = imdilate(Mobj, ones(5)) & ~Mobj;
if ~any(Mbg(:))
    res = NaN;
    return;
end
mu_obj = mean(F(Mobj));
mu_bg = mean(F(Mbg));
res = (mu_obj - mu_bg) / (mu_bg + epsv);
end
