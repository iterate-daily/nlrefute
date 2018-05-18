function [res,times] = isPolynomial(expr)
%ISCONVEX Summary of this function goes here
%   Detailed explanation goes here
    res= false;
    times = 0;
    old = symvar(expr);
    if isempty(old)
        res = true;
        return;
    end
    new = old;
    for i = 1 : length(old)
        new(i) = old(1);
    end
    expr = subs(expr,old,new)
    y = feval(symengine, 'symobj::tolist', old);
    T = feval(symengine, 'Type::PolyExpr', y); 
    if feval(symengine, 'testtype', expr, T) 
        poly = sym2poly(expr);
        times = length(poly) -1;
       res = true;
     end
end

