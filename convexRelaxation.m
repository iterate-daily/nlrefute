function res = convexRelaxation(x,constraints,lb,ub,size,vars)
    addExpr = sym(0);
    for i = 1 : size-1
        addExpr = addExpr+(lb(i) - vars(i))*(ub(i) - vars(i));
    end
    for i = 1 : length(constraints);
        res(i) = constraints(i) + get_a(x,constraints(i),lb,ub,size)*addExpr;
    end   
end