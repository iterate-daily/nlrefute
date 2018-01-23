clear; echo on;
syms x1 x2 real;
vartable = [x1, x2];
% =============================================
% First, initialize the sum of squares program
prog = sosprogram(vartable);   % No decision variables.

% =============================================
% Next, define the inequality

% p(x1,x2) >=  0
p = 4*x1^4 + 4*x1^3*x2 - 7*x1^2*x2^2 - 2*x1*x2^3 + 10*x2^4;

prog = sosineq(prog,p);


% =============================================
% And call solver
prog = sossolve(prog);

% =============================================
% And find z'*Q*z
[Q,Z] = findsos(p);
Q
Z
ans = Z'*int64(Q)*Z
simplify(ans)

echo off;