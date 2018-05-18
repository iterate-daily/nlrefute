sz = 2;
for i=1:sz
   syms (['x',num2str(i)]);
end
x = sym('x',[1,sz]);
%input constraints
%D func order

%example-sine_4_true-unreach-call_true-termination.c
%func =x1 - x1^3/6 + x1^5/120 + x1^7/5040 + 1.01
% func =2- (x1 - x1^3/6 + x1^5/120 + x1^7/5040)
% g = [x1+1.57079632679,-x1 + 1.57079632679]
% D = 7

%example-square_4_true-unreach-call_true-termination.c
% func =1.5 -(1 + 0.5*x1 - 0.125*x1^2 + 0.0625*x1^3 - 0.0390625*x1^4)
func =1 + 0.5*x1 - 0.125*x1^2 + 0.0625*x1^3 - 0.0390625*x1^4
[res,times] = isPolynomial(func)
% g = [x1,1 - x1]
% D = 4
% time = 0
% tstart = tic;
% res = KVH(func,g,D)
% time = toc(tstart)