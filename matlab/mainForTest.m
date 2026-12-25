sz = 10;
for i=1:sz
   syms (['x',num2str(i)]);
end

%type 1
%constraints = [x1^3 + x2*sin(x1) + 2,x1^3 - x2,x1 - 1,-1 - x1,x2 - 1,-1 - x2];
%markConvex = [0,0,1,1,1,1];

%type 2
%constraints = [x1^3 + x2*sin(x1) + 2,0.5 - sin(x1),x1^2 + x2^2 - 1,-x1 - 1,x2 - 1,-1 - x2];
%markConvex = [0,0,1,1,1,1];

%type 3
 constraints = [x1^3 + x2*sin(x1) + 2,0.5 - sin(x1),x1^3 + x2];
 markConvex = [0,0,0];
str = '0.000000 - FLOAT_a ,FLOAT_a + 1';

%str = '-1.570796 - FLOAT_a ,FLOAT_a - 1.570796 ,1.010000 - (((FLOAT_a-(((FLOAT_a*FLOAT_a)*FLOAT_a)/6.000000))+(((((FLOAT_a*FLOAT_a)*FLOAT_a)*FLOAT_a)*FLOAT_a)/120.000000))+(((((((FLOAT_a*FLOAT_a)*FLOAT_a)*FLOAT_a)*FLOAT_a)*FLOAT_a)*FLOAT_a)/5040.000000)) or(((FLOAT_a-(((FLOAT_a*FLOAT_a)*FLOAT_a)/6.000000))+(((((FLOAT_a*FLOAT_a)*FLOAT_a)*FLOAT_a)*FLOAT_a)/120.000000))+(((((((FLOAT_a*FLOAT_a)*FLOAT_a)*FLOAT_a)*FLOAT_a)*FLOAT_a)*FLOAT_a)/5040.000000)) - -1.010000'

% str = ['-10000000000.000000 - FLOAT_a,'...
% 'FLOAT_a - 10000000000.000000,'...
% 'FLOAT_a - 0.000000 ,'...
% '180.000000 - (-0.000000-FLOAT_a),'...
% 'FLOAT_a - 540 ,'...
% '0.000000 - ((-0.000000-FLOAT_a)-(360.000000*1)),'...
% '(2.000000*((-0.000000-FLOAT_a)-(360.000000*1))),']

% str = 'x1 x2'
% array = regexp(str,'or','split')
% for i =1 :length(array)
%     class(array{i})
% end
main(str)

%[res,isReturnRange,lb,ub,x0] = classification(constraints,markConvex)
