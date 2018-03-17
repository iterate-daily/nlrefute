sz = 3;
for i=1:sz
   syms (['x',num2str(i)]);
end
x = sym('x',[1,sz]);
%input constraints

f = x1^3 + x2*sin(x1) + 2;
constraints = [x1^3 - x2];
lb = [-1,-1];
ub = [1,1];
vars = x;
% f: target function
% lb-lower bound ub-upper bound 
% sz - numbers of the variables 
% vars - variables
aBB(x,f,constraints,lb,ub,sz,vars)
%get_a(x,constraints(1),lb,ub,size)
%convexRelaxation(x,constraints,lb,ub,size)
