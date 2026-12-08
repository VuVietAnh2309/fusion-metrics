function m = mean (x, dim)
  % MATLAB's mean: sum(x, dim) / n in double. GNU Octave 11 switched to a compensated sum
  % (sum(x, "extra")), whose different round-off flips exact-equality branches in Q_FMI.m
  % (Q_FMI_core moved by up to 0.12 on the 'saturated' case). Only the forms the .m files use.
  if (isinteger (x) || islogical (x)), x = double (x); end
  if (nargin < 2)
    dim = find (size (x) ~= 1, 1);
    if (isempty (dim)), dim = 1; end
  end
  m = sum (x, dim) ./ size (x, dim);
end
