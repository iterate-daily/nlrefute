function res = convexRelaxation(x,constraints,lb,ub,vars)
    if isempty(constraints)
        res = constraints;
        return
    end
    addExpr = sym(0);
    for i = 1 : length(vars);
        addExpr = addExpr+(lb(i) - vars(i))*(ub(i) - vars(i));
    end
    if isempty(constraints)
        res = constraints;
    else
        for i = 1 : length(constraints);
            res(i) = constraints(i) + get_a(x,constraints(i),lb,ub,vars)*addExpr;
        end
    end
end