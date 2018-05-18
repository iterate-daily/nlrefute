%input  variableNum D func g

function res = KVH(func,g,D)
    func = sym(func);
    g = sym(g);
    var = symvar(func);
    variableNum = length(var);
x = sym('x',[variableNum,1]);
vec_x = sym(zeros(1,variableNum));
for i=1:variableNum
   vec_x(i) = x(i);
end

%mx is the max of gi
[A,b] = equationsToMatrix(g,x);
A = double(A.*(-1));
b = double(b.*(-1));
mx = 0;
options = optimoptions('linprog','Algorithm','interior-point');
for i = 1:length(g)
[x,fval] = linprog(A(i,:),A,b,[],[],[],[],options);
    if -fval + b(i) > mx
        mx = (-fval + b(i));
    end
end
mx = ceil(mx);

g = g./mx;
%g = cat(2,g,1-g)
g = reshape(g,1,length(g));
comb = generate(length(g),D);   %all combination 
combSize = size(comb,1);


vec_c = sym(zeros(1,combSize));
c = sym('c',[combSize,1]);
for i=1:combSize
    vec_c(i) = c(i);
end

sym finalExpresion;
 for i = 1:combSize
      tmp = g.^comb(i,:);
      if i ~= 1
        finalExpresion = (finalExpresion + c(i)*prod(tmp));
      else
          finalExpresion = c(i)*prod(tmp);
      end
 end
 
 equation = (finalExpresion -func);
 equation = expand(equation);
 equation = collect(equation,vec_x);
 co = coeffs(equation,vec_x);
 co = (co == 0);
 [Aeq,beq] = equationsToMatrix(co,vec_c);
A = -1*eye(combSize);
b = zeros(combSize,1);
f = ones(combSize,1);
[solution,fval,exitflag] = linprog(f,A,b,double(Aeq),double(beq),[],[],[],options);
if exitflag > 0
    res = 'unsat';
else
    res = 'unknown';
end
return
% sparse(solution);
%  leftExpresion = subs(finalExpresion,c,solution)
% leftExpresion = simplify(leftExpresion);
% vpa(leftExpresion,2);

function [res] = generate(m,D)  %get the combination
    res = zeros(1,m);
    preTotalRows = 0;
    for i = 1:D
        beginRow = preTotalRows + 1;
        addMatrix = [];
        for j = beginRow:size(res,1)
            aRow = res(j,:);
            for k = 1:m
               tmp = aRow;
               tmp(k) = tmp(k) + 1;
               if isempty(addMatrix)
                   addMatrix = tmp;
               else
                    addMatrix = cat(1,addMatrix,tmp);
               end
            end
        end
        preTotalRows = size(res,1);
        addMatrix = unique(addMatrix,'rows');
        res = cat(1,res,addMatrix);
    end
end
end