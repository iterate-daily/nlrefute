function res = isConvex( expr )
%ISCONVEX Summary of this function goes here
%   Detailed explanation goes here
    res= false;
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
        if length(poly) == 3 && poly(1) > 0
            res = true;
        else
            if length(poly) <= 2
                res = true;
            end
        end
     end
end

