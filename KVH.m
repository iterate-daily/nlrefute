variableNum = 2;
for i=1:variableNum
syms (['x',num2str(i)]);
end
x = sym('x',[variableNum,1]);

variableCell = num2cell(x);
variableCell = reshape(variableCell,1,variableNum);

%input
func = sym(x1^2 - x2 + 1);
g = [x1-1,3-x1,x2,3-x1-x2];
m = length(g); % number of constraints

A = [-1,0;1,0;0,-1;1,1];
b = [-1;3;0;3];
%input
mx = 0;
options = optimoptions('linprog','Algorithm','interior-point-legacy');
for i = 1:length(g)
[x,fval] = linprog(A(i,:),A,b,[],[],[],[],options);
    if -fval + b(i) > mx
        mx = (-fval + b(i));
    end
end

mx = ceil(mx);

g = g./mx;
g = cat(2,g,1-g);

D = 2; % minimum degree

comb = generate(m,D);   %all combination 
combSize = size(comb,1);

for i=1:combSize
syms (['c',num2str(i)]);
end
c = sym('c',[combSize,1]);

sym finalExpresion;

 for i = 1:combSize
      tmp = g.^comb(i,:);
      if i ~= 1
        finalExpresion = (finalExpresion + c(i)*prod(tmp));
      else
          finalExpresion = c(i)*prod(tmp);
      end
 end
 equation = (finalExpresion == func)

equations = [];
for i = 1:combSize
    equations = cat(1,equations,subs(equation,variableCell,rand(1,variableNum)));    
end
% equations
[Aeq,beq] = equationsToMatrix(equations,c);
A = -1*eye(combSize);
b = zeros(combSize,1);
f = ones(combSize,1);
solution = linprog(f,A,b,double(Aeq),double(beq));
leftExpresion = subs(finalExpresion,c,solution);
leftExpresion = simplify(leftExpresion);
leftExpresion = vpa(leftExpresion,2)


function [res] = generate(m,D)
    res = zeros(1,2*m);
    index = 0;
    for i = 1:D
        currentRows = size(res,1);
        for j = index+1:currentRows
            aRow = res(j,:);
            for k = 1:2*m
               tmp = aRow;
               tmp(k) = tmp(k) + 1;
               if k ~= 1 && tmp(k) > tmp(k-1)
                   break
               else
                   res = cat(1,res,tmp);
               end
            end
        end
        index = currentRows;
    end
    rows = size(res,1);
    res
    for i = 1:rows
         y = perms(res(i,:));
         y = unique(y,'rows');
         res = cat(1,res,y);
    end
    res = unique(res,'rows');
end
