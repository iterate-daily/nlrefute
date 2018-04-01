sz = 10;
for i=1:sz
   syms (['x',num2str(i)]);
end

%type 1
constraints = [x1^3 + x2*sin(x1) + 2,x1^3 - x2,x1 - 1,-1 - x1,x2 - 1,-1 - x2];
markConvex = [0,0,1,1,1,1];


%type 3
%constraints = [x1^3 + x2*sin(x1) + 2,0.5 - sin(x1),-x1 - 1,x2 - 1,-1 - x2];
%markConvex = [0,0,1,1,1];




[res,isReturnRange,lb,ub,x0] = classification(constraints,markConvex)
